#include "fit.h"

#include "common.h"
#include "json.h"
#include "llama-cpp.h"
#include "log.h"

#include "ggml-cpp.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <cinttypes>
#include <limits>
#include <set>
#include <string>
#include <vector>

// this enum is only used in llama_params_fit_impl but needs to be defined outside of it to fix a Windows compilation issue
// enum to identify part of a layer for distributing its tensors:
enum common_layer_fraction_t {
    LAYER_FRACTION_NONE = 0, // nothing
    LAYER_FRACTION_ATTN = 1, // attention
    LAYER_FRACTION_UP   = 2, // attention + up
    LAYER_FRACTION_GATE = 3, // attention + up + gate
    LAYER_FRACTION_MOE  = 4, // everything but sparse MoE weights
};

class common_params_fit_exception : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// RAII: send llama logs below min_level to the debug log
struct common_fit_log_scope {
    common_fit_log_scope(ggml_log_level min_level) : min_level(min_level) {
        llama_log_get(&original_logger.callback, &original_logger.user_data);
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            const common_fit_log_scope * self = (const common_fit_log_scope *) user_data;
            const ggml_log_level level_eff = level >= self->min_level ? level : GGML_LOG_LEVEL_DEBUG;
            self->original_logger.callback(level_eff, text, self->original_logger.user_data);
        }, this);
    }

    ~common_fit_log_scope() {
        llama_log_set(original_logger.callback, original_logger.user_data);
    }

    common_fit_log_scope(const common_fit_log_scope &) = delete;
    common_fit_log_scope & operator=(const common_fit_log_scope &) = delete;

private:
    struct {
        ggml_log_callback callback;
        void * user_data;
    } original_logger;
    ggml_log_level min_level;
};

static std::vector<llama_device_memory_data> common_get_device_memory_data_impl(
        const char * path_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level) {
    common_fit_log_scope log_scope(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model * model = llama_model_load_from_file(path_model, mparams_copy);
    if (model == nullptr) {
        throw std::runtime_error("failed to load model");
    }

    llama_context * ctx = llama_init_from_model(model, *cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        throw std::runtime_error("failed to create llama_context from model");
    }

    const size_t nd = llama_model_n_devices(model);
    std::vector<llama_device_memory_data> ret(nd + 1);

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    for (const auto & [buft, mb] : memory_breakdown) {
        if (ggml_backend_buft_is_host(buft)) {
            ret.back().mb.model   += mb.model;
            ret.back().mb.context += mb.context;
            ret.back().mb.compute += mb.compute;
            continue;
        }

        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            continue;
        }
        for (size_t i = 0; i < nd; i++) {
            if (dev == llama_model_get_device(model, i)) {
                ret[i].mb.model   += mb.model;
                ret[i].mb.context += mb.context;
                ret[i].mb.compute += mb.compute;
                break;
            }
        }
    }

    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error("no CPU backend found");
        }
        size_t free;
        size_t total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        ret.back().free  = free;
        ret.back().total = total;
    }
    for (size_t i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);

        size_t free;
        size_t total;
        ggml_backend_dev_memory(dev, &free, &total);

        // Some non-GPU accelerator backends, such as BLAS, report 0/0 and rely on
        // the host-memory fallback. For GPU-like backends, keep 0/0 so --fit does
        // not assign anything to a device with an unknown memory budget.
        if (free == 0 && total == 0) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                LOG_WRN("%s: device %s did not report memory; --fit will not use it\n",
                        __func__, ggml_backend_dev_name(dev));
            } else {
                free  = ret.back().free;
                total = ret.back().total;
            }
        }
        ret[i].free  = free;
        ret[i].total = total;
    }

    devs.clear();
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devs.push_back(llama_model_get_device(model, i));
    }

    hp_ngl         = llama_model_n_layer(model);
    if (mparams->load_mtp) {
        hp_ngl    += llama_model_n_layer_nextn(model);
    }
    hp_n_ctx_train = llama_model_n_ctx_train(model);
    hp_n_expert    = llama_model_n_expert(model);

    common_memory_breakdown_print(ctx);

    llama_free(ctx);
    llama_model_free(model);

    return ret;
}

std::vector<common_memory_breakdown_row> common_fit_measure(
        const char * path_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        uint32_t * n_ctx_train,
        uint32_t * n_ctx,
        ggml_log_level log_level) {
    common_fit_log_scope log_scope(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model(llama_model_load_from_file(path_model, mparams_copy));
    if (!model) {
        throw std::runtime_error("failed to load model");
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), *cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create llama_context from model");
    }

    if (n_ctx_train) {
        *n_ctx_train = llama_model_n_ctx_train(model.get());
    }
    if (n_ctx) {
        *n_ctx = llama_n_ctx(ctx.get());
    }

    return common_memory_breakdown_rows(ctx.get());
}

common_memory_reports common_measure_memory(common_params & params) {
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const char * path_model = params.model.path.c_str();

    common_memory_reports res;

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    // max: what --fit picks now, no-op with -fit off
    {
        auto mparams_fit = mparams;
        auto cparams_fit = cparams;
        common_fit_apply(params, mparams_fit, cparams_fit);
        res.info_max = common_fit_measure(path_model, &mparams_fit, &cparams_fit, &res.n_ctx_train, &res.n_ctx_max, log_level);
    }

    // min: the smallest context --fit may pick (--fit only changes n_ctx when it is 0)
    uint32_t n_ctx_min = cparams.n_ctx;
    if (n_ctx_min == 0 && params.fit_params) {
        const uint32_t n_streams = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
        // -c 0 sets fit_params_min_ctx to UINT32_MAX, cap at n_ctx_train like --fit
        n_ctx_min = (uint32_t) std::min<uint64_t>(
            uint64_t(params.fit_params_min_ctx) * n_streams,
            uint64_t(res.n_ctx_train) * n_streams);
    }
    if (n_ctx_min == 0 || n_ctx_min >= res.n_ctx_max) {
        // nothing to reduce, or -fit off with the trained context
        res.n_ctx_min = res.n_ctx_max;
        res.info_min  = res.info_max;
    } else {
        cparams.n_ctx = n_ctx_min;
        res.info_min  = common_fit_measure(path_model, &mparams, &cparams, nullptr, &res.n_ctx_min, log_level);
    }

    return res;
}

common_device_memory_data_vec common_get_device_memory_data(
        const char * path_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level) {
    std::vector<llama_device_memory_data> impl = common_get_device_memory_data_impl(
            path_model, mparams, cparams, devs, hp_ngl, hp_n_ctx_train, hp_n_expert, log_level);

    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
    }
    return ret;
}

static void common_params_fit_impl(
        const char * path_model, struct llama_model_params * mparams, struct llama_context_params * cparams,
        float * tensor_split, struct llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins_s, uint32_t n_ctx_min, const common_fit_extra_model * extra, enum ggml_log_level log_level) {
    if (mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        throw common_params_fit_exception("llama_params_fit is not implemented for SPLIT_MODE_TENSOR, abort");
    }
    constexpr int64_t MiB = 1024*1024;
    typedef std::vector<llama_device_memory_data> dmds_t;
    const llama_model_params default_mparams = llama_model_default_params();

    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    // with non-unified kv, we need to take into account n_streams
    // for example, if memory can hold more than model's trained context size, we must extend the n_ctx to hold enough n_streams
    const uint32_t n_streams  = cparams->kv_unified ? 1 : std::max<uint32_t>(1, cparams->n_seq_max);
    const bool     n_ctx_auto = cparams->n_ctx == 0;

    dmds_t   dmds_extra;       // memory of the extra model, laid out on the devices of the main model
    uint32_t n_ctx_extra = 0;  // context that memory was measured at

    // the extra model competes for the same memory as the main model, add it to every measurement
    // its memory is measured again whenever the context it follows changes
    auto add_extra_memory = [&](dmds_t & dmds) {
        if (extra == nullptr) {
            return;
        }

        if (dmds_extra.empty() || n_ctx_extra != cparams->n_ctx) {
            std::vector<ggml_backend_dev_t> devs_extra;
            uint32_t ngl_extra = 0;
            uint32_t nct_extra = 0;
            uint32_t nex_extra = 0;

            extra->cparams->n_ctx = cparams->n_ctx;

            LOG_TRC("%s: getting device memory data for the extra model at a context size of %" PRIu32 ":\n",
                __func__, cparams->n_ctx);

            dmds_t measured;
            try {
                measured = common_get_device_memory_data_impl(
                    extra->path_model, extra->mparams, extra->cparams, devs_extra, ngl_extra, nct_extra, nex_extra, log_level);
            } catch (const std::runtime_error & e) {
                // the extra model is optional, fit the main model alone rather than giving up
                LOG_WRN("%s: failed to measure the memory of the extra model, fitting without it: %s\n", __func__, e.what());
                dmds_extra = dmds_t(devs.size() + 1);
                n_ctx_extra = cparams->n_ctx;
                return;
            }

            dmds_extra = dmds_t(devs.size() + 1);
            dmds_extra.back().mb = measured.back().mb;
            for (size_t je = 0; je < devs_extra.size(); je++) {
                for (size_t id = 0; id < devs.size(); id++) {
                    if (devs_extra[je] == devs[id]) {
                        dmds_extra[id].mb.model   += measured[je].mb.model;
                        dmds_extra[id].mb.context += measured[je].mb.context;
                        dmds_extra[id].mb.compute += measured[je].mb.compute;
                        break;
                    }
                }
            }
            if (extra->shares_model) {
                for (llama_device_memory_data & dmd : dmds_extra) {
                    dmd.mb.model = 0;
                }
            }

            n_ctx_extra = cparams->n_ctx;
        }

        for (size_t id = 0; id < dmds.size(); id++) {
            dmds[id].mb.model   += dmds_extra[id].mb.model;
            dmds[id].mb.context += dmds_extra[id].mb.context;
            dmds[id].mb.compute += dmds_extra[id].mb.compute;
        }
    };

    // step 1: get data for default parameters and check whether any changes are necessary in the first place

    LOG_TRC("%s: getting device memory data for initial parameters:\n", __func__);
    dmds_t dmds_full = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);

    // saturate instead of overflowing, this also preserves the UINT32_MAX sentinel of n_ctx_min:
    const uint32_t n_ctx_max       = (uint32_t) std::min<uint64_t>(uint64_t(hp_nct)    * n_streams, UINT32_MAX);
    const uint32_t n_ctx_min_total = (uint32_t) std::min<uint64_t>(uint64_t(n_ctx_min) * n_streams, UINT32_MAX);

    // llama_context would use only hp_nct in total for n_ctx == 0, resolve the context before measuring anything else:
    if (n_ctx_auto) {
        cparams->n_ctx = n_ctx_max;
        if (n_streams > 1) {
            LOG_TRC("%s: context size unset and KV cache not unified -> using %" PRIu32 " for %" PRIu32 " sequences:\n",
                __func__, n_ctx_max, n_streams);
            dmds_full = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);
        }
    }
    add_extra_memory(dmds_full);

    const size_t nd = devs.size(); // number of devices

    std::vector<int64_t> margins; // this function uses int64_t rather than size_t for memory sizes to more conveniently handle deficits
    margins.reserve(nd);
    if (nd == 0) {
        margins.push_back(margins_s[0]);
    } else {
        for (size_t id = 0; id < nd; id++) {
            margins.push_back(margins_s[id]);
        }
    }

    std::vector<std::string> dev_names;
    {
        dev_names.reserve(nd);
        size_t max_length = 0;
        for (const auto & dev : devs) {
            std::string name = ggml_backend_dev_name(dev);
            name += " (";
            name += ggml_backend_dev_description(dev);
            name += ")";
            dev_names.push_back(name);
            max_length = std::max(max_length, name.length());
        }
        for (std::string & dn : dev_names) {
            dn.insert(dn.end(), max_length - dn.length(), ' ');
        }
    }

    int64_t sum_free            = 0;
    int64_t sum_projected_free  = 0;
    int64_t sum_projected_used  = 0;
    int64_t sum_projected_model = 0;
    std::vector<int64_t> projected_free_per_device;
    projected_free_per_device.reserve(nd);

    if (nd == 0) {
        sum_projected_used = dmds_full.back().mb.total();
        sum_free           = dmds_full.back().total;
        sum_projected_free = sum_free - sum_projected_used;
        LOG_TRC("%s: projected to use %" PRId64 " MiB of host memory vs. %" PRId64 " MiB of total host memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (sum_projected_free >= margins[0]) {
            LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of system memory, no changes needed\n",
                __func__, sum_projected_free/MiB, margins[0]/MiB);
            return;
        }
    } else {
        if (nd > 1) {
            LOG_TRC("%s: projected memory use with initial parameters [MiB]:\n", __func__);
        }
        for (size_t id = 0; id < nd; id++) {
            const llama_device_memory_data & dmd = dmds_full[id];

            const int64_t projected_used = dmd.mb.total();
            const int64_t projected_free = dmd.free - projected_used;
            projected_free_per_device.push_back(projected_free);

            sum_free            += dmd.free;
            sum_projected_used  += projected_used;
            sum_projected_free  += projected_free;
            sum_projected_model += dmd.mb.model;

            if (nd > 1) {
                LOG_TRC("%s:   - %s: %6" PRId64 " total, %6" PRId64 " used, %6" PRId64 " free vs. target of %6" PRId64 "\n",
                    __func__, dev_names[id].c_str(), dmd.total/MiB, projected_used/MiB, projected_free/MiB, margins[id]/MiB);
            }
        }
        assert(sum_free >= 0 && sum_projected_used >= 0);
        LOG_TRC("%s: projected to use %" PRId64 " MiB of device memory vs. %" PRId64 " MiB of free device memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (nd == 1) {
            if (projected_free_per_device[0] >= margins[0]) {
                LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of free device memory, no changes needed\n",
                    __func__, projected_free_per_device[0]/MiB, margins[0]/MiB);
                return;
            }
        } else {
            bool changes_needed = false;
            for (size_t id = 0; id < nd; id++) {
                if (projected_free_per_device[id] < margins[id]) {
                    changes_needed = true;
                    break;
                }
            }
            if (!changes_needed) {
                LOG_TRC("%s: targets for free memory can be met on all devices, no changes needed\n", __func__);
                return;
            }
        }
    }

    // step 2: try reducing memory use by reducing the context size

    {
        int64_t global_surplus = sum_projected_free;
        if (nd == 0) {
            global_surplus -= margins[0];
        } else {
            for (size_t id = 0; id < nd; id++) {
                global_surplus -= margins[id];
            }
        }
        if (global_surplus < 0) {
            if (nd <= 1) {
                LOG_TRC("%s: cannot meet free memory target of %" PRId64 " MiB, need to reduce device memory by %" PRId64 " MiB\n",
                    __func__, margins[0]/MiB, -global_surplus/MiB);
            } else {
                LOG_TRC(
                    "%s: cannot meet free memory targets on all devices, need to use %" PRId64 " MiB less in total\n",
                    __func__, -global_surplus/MiB);
            }
            if (n_ctx_auto) {
                if (n_ctx_max > n_ctx_min_total) {
                    int64_t sum_used_target = sum_free;
                    if (nd == 0) {
                        sum_used_target -= margins[0];
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_used_target -= margins[id];
                        }
                    }
                    if (nd > 1) {
                        // for multiple devices we need to be more conservative in terms of how much context we think can fit:
                        //   - for dense models only whole layers can be assigned to devices
                        //   - for MoE models only whole tensors can be assigned to devices, which we estimate to be <= 1/3 of a layer
                        //   - on average we expect a waste of 0.5 layers/tensors per device
                        //   - use slightly more than the expected average for nd devices to be safe
                        const int64_t model_per_layer = sum_projected_model / std::min(uint32_t(mparams->n_gpu_layers), hp_ngl);
                        sum_used_target -= (nd + 1) * model_per_layer / (hp_nex == 0 ? 2 : 6);
                    }

                    int64_t sum_projected_used_min_ctx = 0;
                    cparams->n_ctx = n_ctx_min_total;
                    dmds_t dmds_min_ctx = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);
                    add_extra_memory(dmds_min_ctx);
                    if (nd == 0) {
                        sum_projected_used_min_ctx = dmds_min_ctx.back().mb.total();
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_projected_used_min_ctx += dmds_min_ctx[id].mb.total();
                        }
                    }
                    if (sum_used_target > sum_projected_used_min_ctx) {
                        // linear interpolation between minimum and maximum context size:
                        cparams->n_ctx += (n_ctx_max - n_ctx_min_total) * (sum_used_target - sum_projected_used_min_ctx)
                            / (sum_projected_used - sum_projected_used_min_ctx);
                        // round down context for CUDA backend, keep it divisible by the number of streams:
                        const uint32_t align = 256 * n_streams;
                        cparams->n_ctx = std::max(cparams->n_ctx - cparams->n_ctx % align, n_ctx_min_total);

                        const int64_t bytes_per_ctx = (sum_projected_used - sum_projected_used_min_ctx) / (n_ctx_max - n_ctx_min_total);
                        const int64_t memory_reduction = (n_ctx_max - cparams->n_ctx) * bytes_per_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                        if (nd <= 1) {
                            LOG_TRC("%s: entire model can be fit by reducing context\n", __func__);
                            return;
                        }
                        LOG_TRC("%s: entire model should be fit across devices by reducing context\n", __func__);
                    } else {
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                    }
                } else {
                    if (n_ctx_min == UINT32_MAX) {
                        LOG_TRC("%s: user has requested full context size of %" PRIu32 " -> no change\n", __func__, n_ctx_max);
                    } else {
                        LOG_TRC("%s: default model context size is %" PRIu32 " which is <= the min. context size of %" PRIu32 " -> no change\n",
                            __func__, n_ctx_max, n_ctx_min_total);
                    }
                }
            } else {
                LOG_TRC("%s: context size set by user to %" PRIu32 " -> no change\n", __func__, cparams->n_ctx);
            }
        }
    }
    if (nd == 0) {
        throw common_params_fit_exception("was unable to fit model into system memory by reducing context, abort");
    }

    if (mparams->n_gpu_layers != default_mparams.n_gpu_layers) {
        throw common_params_fit_exception("n_gpu_layers already set by user to " + std::to_string(mparams->n_gpu_layers) + ", abort");
    }
    if (nd > 1) {
        if (!tensor_split) {
            throw common_params_fit_exception("did not provide a buffer to write the tensor_split to, abort");
        }
        if (mparams->tensor_split) {
            for (size_t id = 0; id < nd; id++) {
                if (mparams->tensor_split[id] != 0.0f) {
                    throw common_params_fit_exception("model_params::tensor_split already set by user, abort");
                }
            }
        }
        if (mparams->split_mode == LLAMA_SPLIT_MODE_ROW) {
            throw common_params_fit_exception("changing weight allocation for LLAMA_SPLIT_MODE_ROW not implemented, abort");
        }
    }
    if (!tensor_buft_overrides) {
        throw common_params_fit_exception("did not provide buffer to set tensor_buft_overrides, abort");
    }
    if (mparams->tensor_buft_overrides && (mparams->tensor_buft_overrides->pattern || mparams->tensor_buft_overrides->buft)) {
        throw common_params_fit_exception("model_params::tensor_buft_overrides already set by user, abort");
    }

    // step 3: iteratively fill the back to front with "dense" layers
    //   - for a dense model simply fill full layers, giving each device a contiguous slice of the model
    //   - for a MoE model, same as dense model but with all MoE tensors in system memory

    // utility function that returns a static C string matching the tensors for a specific layer index and layer fraction:
    auto get_overflow_pattern = [&](const size_t il, const common_layer_fraction_t lf) -> const char * {
        constexpr size_t n_strings = 1000;
        if (il >= n_strings) {
            throw std::runtime_error("at most " + std::to_string(n_strings) + " model layers are supported");
        }
        switch (lf) {
            case LAYER_FRACTION_ATTN: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|up|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_UP: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_GATE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_down.*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_MOE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
                }
                return patterns[il].c_str();
            }
            default:
                GGML_ABORT("fatal error");
        }
    };

    struct ngl_t {
        uint32_t n_layer = 0; // number of total layers
        uint32_t n_part  = 0; // number of partial layers, <= n_layer

        // for the first partial layer varying parts can overflow, all further layers use LAYER_FRACTION_MOE:
        common_layer_fraction_t overflow_type = LAYER_FRACTION_MOE;

        uint32_t n_full() const {
            assert(n_layer >= n_part);
            return n_layer - n_part;
        }
    };

    const size_t ntbo = llama_max_tensor_buft_overrides();

    // utility function to set n_gpu_layers and tensor_split
    auto set_ngl_tensor_split_tbo = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts,
            llama_model_params & mparams) {
        mparams.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            mparams.n_gpu_layers += ngl_per_device[id].n_layer;
            if (nd > 1) {
                tensor_split[id] = ngl_per_device[id].n_layer;
            }
        }
        assert(uint32_t(mparams.n_gpu_layers) <= hp_ngl + 1);
        uint32_t il0 = hp_ngl + 1 - mparams.n_gpu_layers; // start index for tensor buft overrides

        mparams.tensor_split = tensor_split;

        size_t itbo = 0;
        for (size_t id = 0; id < nd; id++) {
            il0 += ngl_per_device[id].n_full();
            for (uint32_t il = il0; il < il0 + ngl_per_device[id].n_part; il++) {
                if (itbo + 1 >= ntbo) {
                    tensor_buft_overrides[itbo].pattern = nullptr;
                    tensor_buft_overrides[itbo].buft    = nullptr;
                    itbo++;
                    mparams.tensor_buft_overrides = tensor_buft_overrides;
                    throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                        + std::to_string(ntbo) + " is insufficient for model");
                }
                tensor_buft_overrides[itbo].pattern = get_overflow_pattern(il, il == il0 ? ngl_per_device[id].overflow_type : LAYER_FRACTION_MOE);
                tensor_buft_overrides[itbo].buft = il == il0 ? overflow_bufts[id] : ggml_backend_cpu_buffer_type();
                itbo++;
            }
            il0 += ngl_per_device[id].n_part;
        }
        tensor_buft_overrides[itbo].pattern = nullptr;
        tensor_buft_overrides[itbo].buft    = nullptr;
        itbo++;
        mparams.tensor_buft_overrides = tensor_buft_overrides;
    };

    // utility function that returns the memory use per device for given numbers of layers per device
    auto get_memory_for_layers = [&](
            const char * func_name,
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) -> std::vector<int64_t> {
        llama_model_params mparams_copy = *mparams;
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, mparams_copy);

        dmds_t dmd_nl = common_get_device_memory_data_impl(
            path_model, &mparams_copy, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);
        add_extra_memory(dmd_nl);

        LOG_TRC("%s: memory for test allocation by device:\n", func_name);
        for (size_t id = 0; id < nd; id++) {
            const ngl_t & n = ngl_per_device[id];
            LOG_TRC(
                "%s: id=%zu, n_layer=%2" PRIu32 ", n_part=%2" PRIu32 ", overflow_type=%d, mem=%6" PRId64 " MiB\n",
                func_name, id, n.n_layer, n.n_part, int(n.overflow_type), dmd_nl[id].mb.total()/MiB);
        }

        std::vector<int64_t> ret;
        ret.reserve(nd);
        for (size_t id = 0; id < nd; id++) {
            ret.push_back(dmd_nl[id].mb.total());
        }
        return ret;
    };

    int64_t global_surplus_cpu_moe = 0;
    if (hp_nex > 0) {
        const static std::string pattern_moe_all = "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps"; // matches all MoE tensors
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        tensor_buft_overrides[0] = {pattern_moe_all.c_str(), cpu_buft};
        tensor_buft_overrides[1] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;

        LOG_TRC("%s: getting device memory data with all MoE tensors moved to system memory:\n", __func__);
        dmds_t dmds_cpu_moe = common_get_device_memory_data_impl(
            path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);
        add_extra_memory(dmds_cpu_moe);

        for (size_t id = 0; id < nd; id++) {
            global_surplus_cpu_moe += dmds_cpu_moe[id].free;
            global_surplus_cpu_moe -= int64_t(dmds_cpu_moe[id].mb.total()) + margins[id];
        }

        if (global_surplus_cpu_moe > 0) {
            LOG_TRC("%s: with only dense weights in device memory there is a total surplus of %" PRId64 " MiB\n",
                __func__, global_surplus_cpu_moe/MiB);
        } else {
            LOG_TRC("%s: with only dense weights in device memory there is still a total deficit of %" PRId64 " MiB\n",
                __func__, -global_surplus_cpu_moe/MiB);
        }

        // reset
        tensor_buft_overrides[0] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;
    }

    std::vector<int64_t> targets; // maximum acceptable memory use per device
    targets.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        targets.push_back(dmds_full[id].free - margins[id]);
        LOG_TRC("%s: id=%zu, target=%" PRId64 " MiB\n", __func__, id, targets[id]/MiB);
    }

    std::vector<ggml_backend_buffer_type_t> overflow_bufts; // which bufts the first partial layer of a device overflows to:
    overflow_bufts.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        overflow_bufts.push_back(ggml_backend_cpu_buffer_type());
    }

    std::vector<ngl_t> ngl_per_device(nd);
    std::vector<int64_t> mem = get_memory_for_layers(__func__, ngl_per_device, overflow_bufts);

    // optimize the number of layers per device using the method of false position:
    //   - ngl_per_device has 0 layers for each device, lower bound
    //   - try a "high" configuration where a device is given all unassigned layers
    //   - interpolate the memory use / layer between low and high linearly to get a guess where it meets our target
    //   - check memory use of our guess, replace either the low or high bound
    //   - once we only have a difference of a single layer, stop and return the lower bound that just barely still fits
    //   - the last device has the output layer, which cannot be a partial layer
    if (hp_nex == 0) {
        LOG_TRC("%s: filling dense layers back-to-front:\n", __func__);
    } else {
        LOG_TRC("%s: filling dense-only layers back-to-front:\n", __func__);
    }
    for (int id = nd - 1; id >= 0; id--) {
        uint32_t n_unassigned = hp_ngl + 1;
        for (size_t jd = id + 1; jd < nd; ++jd) {
            assert(n_unassigned >= ngl_per_device[jd].n_layer);
            n_unassigned -= ngl_per_device[jd].n_layer;
        }

        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        ngl_per_device_high[id].n_layer = n_unassigned;
        if (hp_nex > 0) {
            ngl_per_device_high[id].n_part = size_t(id) < nd - 1 ? ngl_per_device_high[id].n_layer : ngl_per_device_high[id].n_layer - 1;
        }
        if (ngl_per_device_high[id].n_layer > 0) {
            std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);
            if (mem_high[id] > targets[id]) {
                assert(ngl_per_device_high[id].n_layer > ngl_per_device[id].n_layer);
                uint32_t delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                LOG_TRC("%s: start filling device %" PRIu32 ", delta=%" PRIu32 "\n", __func__, id, delta);
                while (delta > 1) {
                    uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                    step_size = std::max(step_size, uint32_t(1));
                    step_size = std::min(step_size, delta - 1);

                    std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                    ngl_per_device_test[id].n_layer += step_size;
                    if (hp_nex) {
                        ngl_per_device_test[id].n_part += size_t(id) == nd - 1 && ngl_per_device_test[id].n_part == 0 ?
                            step_size - 1 : step_size; // the first layer is the output layer which must always be full
                    }
                    const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                    if (mem_test[id] <= targets[id]) {
                        ngl_per_device = ngl_per_device_test;
                        mem            = mem_test;
                        LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
                    } else {
                        ngl_per_device_high = ngl_per_device_test;
                        mem_high            = mem_test;
                        LOG_TRC("%s: set ngl_per_device_high[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device_high[id].n_layer);
                    }
                    delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                }
            } else {
                assert(ngl_per_device_high[id].n_layer == n_unassigned);
                ngl_per_device = ngl_per_device_high;
                mem            = mem_high;
                LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers, %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, mem[id]/MiB, projected_margin/MiB);
    }
    if (hp_nex == 0 || global_surplus_cpu_moe <= 0) {
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
        return;
    }

    // step 4: for a MoE model where all dense tensors fit,
    //     convert the dense-only layers in the back to full layers in the front until all devices are full
    // essentially the same procedure as for the dense-only layers except front-to-back
    // also, try fitting at least part of one more layer to reduce waste for "small" GPUs with e.g. 24 GiB VRAM

    size_t id_dense_start = nd;
    for (int id = nd - 1; id >= 0; id--) {
        if (ngl_per_device[id].n_layer > 0) {
            id_dense_start = id;
            continue;
        }
        break;
    }
    assert(id_dense_start < nd);

    LOG_TRC("%s: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:\n", __func__);
    for (size_t id = 0; id <= id_dense_start && id_dense_start < nd; id++) {
        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        for (size_t jd = id_dense_start; jd < nd; jd++) {
            const uint32_t n_layer_move = jd < nd - 1 ? ngl_per_device_high[jd].n_layer : ngl_per_device_high[jd].n_layer - 1;
            ngl_per_device_high[id].n_layer += n_layer_move;
            ngl_per_device_high[jd].n_layer -= n_layer_move;
            ngl_per_device_high[jd].n_part = 0;
        }
        size_t id_dense_start_high = nd - 1;
        std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);

        if (mem_high[id] > targets[id]) {
            assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
            uint32_t delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            while (delta > 1) {
                uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                step_size = std::max(step_size, uint32_t(1));
                step_size = std::min(step_size, delta - 1);

                std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                size_t id_dense_start_test = id_dense_start;
                uint32_t n_converted_test = 0;
                for (;id_dense_start_test < nd; id_dense_start_test++) {
                    const uint32_t n_convert_jd = std::min(step_size - n_converted_test, ngl_per_device_test[id_dense_start_test].n_part);
                    ngl_per_device_test[id_dense_start_test].n_layer -= n_convert_jd;
                    ngl_per_device_test[id_dense_start_test].n_part -= n_convert_jd;
                    ngl_per_device_test[id].n_layer += n_convert_jd;
                    n_converted_test += n_convert_jd;

                    if (ngl_per_device_test[id_dense_start_test].n_part > 0) {
                        break;
                    }
                }
                const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                if (mem_test[id] <= targets[id]) {
                    ngl_per_device = ngl_per_device_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                } else {
                    ngl_per_device_high = ngl_per_device_test;
                    mem_high            = mem_test;
                    id_dense_start_high = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device_high[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start_high=%zu\n",
                        __func__, id, ngl_per_device_high[id].n_layer, ngl_per_device_high[id].n_part, id_dense_start_high);
                }
                assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
                delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            }
        } else {
            ngl_per_device = ngl_per_device_high;
            mem            = mem_high;
            id_dense_start = id_dense_start_high;
            LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
        }

        // try to fit at least part of one more layer
        if (ngl_per_device[id_dense_start].n_layer > (id < nd - 1 ? 0 : 1)) {
            std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
            size_t id_dense_start_test = id_dense_start;
            ngl_per_device_test[id_dense_start_test].n_layer--;
            ngl_per_device_test[id_dense_start_test].n_part--;
            ngl_per_device_test[id].n_layer++;
            ngl_per_device_test[id].n_part++;
            if (ngl_per_device_test[id_dense_start_test].n_part == 0) {
                id_dense_start_test++;
            }
            ngl_per_device_test[id].overflow_type = LAYER_FRACTION_UP;
            std::vector<ggml_backend_buffer_type_t> overflow_bufts_test = overflow_bufts;
            if (id < nd - 1) {
                overflow_bufts_test[id] = ggml_backend_dev_buffer_type(devs[id + 1]);
            }
            LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP\n", __func__);
            std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
            if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                ngl_per_device = ngl_per_device_test;
                overflow_bufts = overflow_bufts_test;
                mem            = mem_test;
                id_dense_start = id_dense_start_test;
                LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", UP), id_dense_start=%zu\n",
                    __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);

                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_GATE;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_GATE\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", GATE), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            } else {
                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_ATTN;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_ATTN\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", ATTN), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    // print info for devices that were not changed during the conversion from dense only to full layers:
    for (size_t id = id_dense_start + 1; id < nd; id++) {
        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
}

enum common_params_fit_status common_fit_params(
        const char * path_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins,
        uint32_t n_ctx_min,
        const common_fit_extra_model * extra,
        ggml_log_level log_level) {
    const int64_t t0_us = llama_time_us();
    common_params_fit_status status = COMMON_PARAMS_FIT_STATUS_SUCCESS;
    try {
        common_params_fit_impl(path_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins, n_ctx_min, extra, log_level);
        LOG_TRC("%s: successfully fit params to free device memory\n", __func__);
    } catch (const common_params_fit_exception & e) {
        LOG_WRN("%s: failed to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_FAILURE;
    } catch (const std::runtime_error & e) {
        LOG_ERR("%s: encountered an error while trying to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_ERROR;
    }
    const int64_t t1_us = llama_time_us();
    LOG_TRC("%s: fitting params to free memory took %.2f seconds\n", __func__, (t1_us - t0_us) * 1e-6);
    return status;
}

std::vector<common_memory_breakdown_row> common_memory_breakdown_rows(const struct llama_context * ctx) {
    const auto * model = llama_get_model(ctx);

    std::vector<ggml_backend_dev_t> devices;
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devices.push_back(llama_model_get_device(model, i));
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    const std::vector<std::string> desc_prefixes_strip = {"NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "};

    // track seen buffer types to avoid double counting:
    std::set<ggml_backend_buffer_type_t> seen_buffer_types;

    // accumulative memory breakdown for each device and for host:
    std::vector<llama_memory_breakdown_data> mb_dev(devices.size());
    llama_memory_breakdown_data              mb_host;

    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (ggml_backend_buft_is_host(buft)) {
            mb_host.model   += mb.model;
            mb_host.context += mb.context;
            mb_host.compute += mb.compute;
            seen_buffer_types.insert(buft);
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev) {
            int i_dev = -1;
            for (size_t i = 0; i < devices.size(); i++) {
                if (devices[i] == dev) {
                    i_dev = i;
                    break;
                }
            }
            if (i_dev != -1) {
                mb_dev[i_dev].model   += mb.model;
                mb_dev[i_dev].context += mb.context;
                mb_dev[i_dev].compute += mb.compute;
                seen_buffer_types.insert(buft);
                continue;
            }
        }
    }

    std::vector<common_memory_breakdown_row> rows;
    rows.reserve(devices.size() + 1 + memory_breakdown.size());

    for (size_t i = 0; i < devices.size(); i++) {
        ggml_backend_dev_t dev = devices[i];

        common_memory_breakdown_row row;
        row.kind        = common_memory_breakdown_row::DEVICE;
        row.name        = ggml_backend_dev_name(dev);
        row.description = ggml_backend_dev_description(dev);
        for (const std::string & prefix : desc_prefixes_strip) {
            if (row.description.length() >= prefix.length() && row.description.substr(0, prefix.length()) == prefix) {
                row.description = row.description.substr(prefix.length());
            }
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        row.total   = total;
        row.free    = free;
        row.model   = mb_dev[i].model;
        row.context = mb_dev[i].context;
        row.compute = mb_dev[i].compute;
        rows.push_back(std::move(row));
    }

    {
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::HOST;
        row.name    = "Host";
        row.model   = mb_host.model;
        row.context = mb_host.context;
        row.compute = mb_host.compute;
        rows.push_back(std::move(row));
    }

    // all remaining buffer types:
    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (seen_buffer_types.count(buft) == 1) {
            continue;
        }
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::BUFFER_TYPE;
        row.name    = ggml_backend_buft_name(buft);
        row.model   = mb.model;
        row.context = mb.context;
        row.compute = mb.compute;
        rows.push_back(std::move(row));

        seen_buffer_types.insert(buft);
    }

    return rows;
}

void common_memory_breakdown_print(const struct llama_context * ctx) {
    const std::vector<common_memory_breakdown_row> rows = common_memory_breakdown_rows(ctx);

    std::vector<std::array<std::string, 9>> table_data;
    table_data.reserve(rows.size() + 1);

    // same data as the table below, for --log-jsonl consumers
    common_json json_rows = common_json::array();
    const std::string template_header = "%s: | %s | %s   %s    %s   %s   %s   %s    %s |\n";
    const std::string template_gpu    = "%s: | %s | %s = %s + (%s = %s + %s + %s) + %s |\n";
    const std::string template_other  = "%s: | %s | %s   %s    %s = %s + %s + %s    %s |\n";

    table_data.push_back({template_header, "memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"});

    constexpr size_t MiB = 1024 * 1024;

    for (const auto & row : rows) {
        const size_t self = row.model + row.context + row.compute;

        if (row.kind == common_memory_breakdown_row::DEVICE) {
            const int64_t unaccounted = row.total - row.free - static_cast<int64_t>(self);

            table_data.push_back({
                template_gpu,
                "  - " + row.name + " (" + row.description + ")",
                std::to_string(row.total / MiB),
                std::to_string(row.free / MiB),
                std::to_string(self / MiB),
                std::to_string(row.model / MiB),
                std::to_string(row.context / MiB),
                std::to_string(row.compute / MiB),
                std::to_string(unaccounted / static_cast<int64_t>(MiB))});

            json_rows.push_back({
                {"kind",        "device"},
                {"name",        row.name},
                {"description", row.description},
                {"total",       row.total / MiB},
                {"free",        row.free / MiB},
                {"self",        self / MiB},
                {"model",       row.model / MiB},
                {"context",     row.context / MiB},
                {"compute",     row.compute / MiB},
                {"unaccounted", unaccounted / static_cast<int64_t>(MiB)},
            });
            continue;
        }

        table_data.push_back({
            template_other,
            "  - " + row.name,
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(row.model / MiB),
            std::to_string(row.context / MiB),
            std::to_string(row.compute / MiB),
            ""}); // unaccounted

        json_rows.push_back({
            {"kind",    row.kind == common_memory_breakdown_row::HOST ? "host" : "buffer_type"},
            {"name",    row.name},
            {"self",    self / MiB},
            {"model",   row.model / MiB},
            {"context", row.context / MiB},
            {"compute", row.compute / MiB},
        });
    }

    for (size_t j = 1; j < table_data[0].size(); j++) {
        size_t max_len = 0;
        for (const auto & td : table_data) {
            max_len = std::max(max_len, td[j].length());
        }
        for (auto & td : table_data) {
            td[j].insert(j == 1 ? td[j].length() : 0, max_len - td[j].length(), ' ');
        }
    }
    for (const auto & td : table_data) {
        LOG_TRC(td[0].c_str(),
            __func__, td[1].c_str(), td[2].c_str(), td[3].c_str(), td[4].c_str(), td[5].c_str(),
            td[6].c_str(), td[7].c_str(), td[8].c_str());
    }

    LOG_JSON("fit_memory_breakdown", common_json({
        {"unit", "MiB"},
        {"rows", json_rows},
    }));
}

void common_fit_print(
        const char * path_model,
        llama_model_params * mparams,
        llama_context_params * cparams) {
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    auto dmd = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);
    GGML_ASSERT(dmd.size() == devs.size() + 1);

    for (size_t id = 0; id < devs.size(); id++) {
        printf("%s ",  ggml_backend_dev_name(devs[id]));
        printf("%zu ", dmd[id].mb.model/1024/1024);
        printf("%zu ", dmd[id].mb.context/1024/1024);
        printf("%zu ", dmd[id].mb.compute/1024/1024);
        printf("\n");
    }

    printf("Host ");
    printf("%zu ", dmd.back().mb.model/1024/1024);
    printf("%zu ", dmd.back().mb.context/1024/1024);
    printf("%zu ", dmd.back().mb.compute/1024/1024);
    printf("\n");
}

// ---------------------------------------------------------------------------

// Kvex: balance the layer split across the devices so that each device is left with roughly the
// same free VRAM once the weights, the KV pools (full ctx) and the MTP draft are allocated.
//
// the default split is proportional to the free VRAM at load time and does not account for the KV
// pools (proportional to the attn layers of each device) and the MTP draft, so the devices end up
// unbalanced. here the per-device footprint is estimated from the GGUF (the exact weight sizes)
// plus the dense KV pool of every attn layer (gather-FA path) and the draft context's KV cache,
// and the MTP block is modeled with the criterion the model loader uses (the device with the most
// free VRAM, measured before the weights are loaded). the resulting per-device layer counts are
// written to tensor_split, which the model loader consumes as contiguous blocks (the same
// mechanism --fit uses). the SSM state is modeled; the per-device context-init overhead (cuda
// context, compute buffers, draft ctx buffers) is not predicted from the GGUF, so it is
// reserved per device via --kvex-balance-reserve (MiB, 0 = off)

namespace {

struct kvex_balance_dev {
    ggml_backend_dev_t dev;
    size_t free   = 0;
    size_t total  = 0;
    size_t layers = 0; // assigned slots (blk layers + the output slot)
    size_t base   = 0; // bytes of the assigned slots (weights + main KV pools)
    size_t pools  = 0; // main KV pool bytes among the assigned slots
    size_t mmproj = 0; // estimated bytes of the multimodal projection model on this device
    int64_t extra = 0; // net bytes from the MTP move and the draft pool
};

// the per-device slot counts that equalize the final free VRAM for a given MTP device
static std::vector<size_t> kvex_balance_solve(
        std::vector<kvex_balance_dev> & d,
        const std::vector<size_t> & slot,
        const std::vector<size_t> & slot_pool,
        int i_gpu_start, int act_gpu_layers,
        size_t f_tgt, int64_t mtp_weights, int64_t draft_pool,
        size_t mtp, size_t extra_per_dev, size_t reserve, size_t n_pinned) {
    const size_t n = d.size();
    const size_t tail = n - 1; // the split puts the tail slots (nextn layers, output) on the last device

    for (auto & e : d) {
        // the F16 materialization buffer and the context-init reserve are fixed costs of every device
        e.extra = (int64_t) extra_per_dev + (int64_t) reserve;
    }
    // the MTP block and the output live on the MTP device; the tail device's base includes them,
    // so when the MTP device is not the tail the bytes move through the extra accounting
    d[mtp].extra += draft_pool;
    // the draft context adds its own compute-buffer overhead on the MTP device, roughly one more
    // context-init reserve (the draft is a single layer with the same head config as the target)
    if (draft_pool > 0) {
        d[mtp].extra += (int64_t) reserve;
    }
    if (tail != mtp) {
        d[mtp].extra += mtp_weights;
        d[tail].extra -= mtp_weights;
    }

    std::vector<size_t> counts(n, 0);
    std::vector<int64_t> prefix((size_t) act_gpu_layers + 1, 0);
    for (int k = 0; k < act_gpu_layers; ++k) {
        prefix[(size_t) k + 1] = prefix[(size_t) k] + (int64_t) slot[(size_t) i_gpu_start + (size_t) k];
    }

    // the tail device keeps the pinned slots (nextn layers + output)
    const size_t m_max = (size_t) act_gpu_layers - std::min(n_pinned, (size_t) act_gpu_layers);
    int64_t cum_target = 0;
    size_t cum_slots = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i + 1 == n) {
            counts[i] = (size_t) act_gpu_layers - cum_slots;
            break;
        }
        // target base bytes of device i: the final free must be f_tgt on every device
        cum_target += std::max<int64_t>(0, (int64_t) d[i].free - (int64_t) f_tgt - d[i].extra);
        size_t m = cum_slots;
        while (m < m_max && prefix[m] < cum_target) {
            ++m;
        }
        counts[i] = m - cum_slots;
        cum_slots = m;
    }

    size_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        d[i].layers = counts[i];
        d[i].base   = (size_t) (prefix[off + counts[i]] - prefix[off]);
        d[i].pools  = 0;
        for (size_t k = 0; k < counts[i]; ++k) {
            d[i].pools += slot_pool[(size_t) i_gpu_start + off + k];
        }
        off += counts[i];
    }
    return counts;
}

// the per-device slot counts that maximize the smallest "free VRAM per full-ctx pool byte" ratio:
// every device reaches the pool exhaust at the same context, so the RAM spill starts everywhere at
// once. the pools grow on demand and spill to RAM (no cap), so this is the dynamic-regime objective
static std::vector<size_t> kvex_balance_solve_proportional(
        std::vector<kvex_balance_dev> & d,
        const std::vector<size_t> & slot,
        const std::vector<size_t> & slot_pool,
        int i_gpu_start, int act_gpu_layers,
        int64_t mtp_weights, int64_t draft_pool,
        size_t mtp, size_t extra_per_dev, size_t reserve, size_t n_pinned) {
    const size_t n = d.size();
    const size_t tail = n - 1;

    for (auto & e : d) {
        // the F16 materialization buffer and the context-init reserve are fixed costs of every device
        e.extra = (int64_t) extra_per_dev + (int64_t) reserve;
    }
    // the MTP block and the output live on the MTP device; the tail device's base includes them,
    // so when the MTP device is not the tail the bytes move through the extra accounting
    d[mtp].extra += draft_pool;
    // the draft context adds its own compute-buffer overhead on the MTP device, roughly one more
    // context-init reserve (the draft is a single layer with the same head config as the target)
    if (draft_pool > 0) {
        d[mtp].extra += (int64_t) reserve;
    }
    if (tail != mtp) {
        d[mtp].extra += mtp_weights;
        d[tail].extra -= mtp_weights;
    }

    // prefix sums of the static bytes (weights + SSM state) and of the full-ctx pool demand
    const size_t act = (size_t) act_gpu_layers;
    std::vector<int64_t> pref_static(act + 1, 0);
    std::vector<int64_t> pref_pool(act + 1, 0);
    for (size_t k = 0; k < act; ++k) {
        const size_t il = (size_t) i_gpu_start + k;
        pref_static[k + 1] = pref_static[k] + (int64_t) (slot[il] - slot_pool[il]);
        pref_pool[k + 1]   = pref_pool[k]   + (int64_t) slot_pool[il];
    }

    // dp[i * (act + 1) + k]: best min-ratio after placing the first k slots on devices 0..i-1
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dp((n + 1) * (act + 1), -inf);
    std::vector<int64_t> back((n + 1) * (act + 1), -1);
    auto & DP = [&](size_t i, size_t k) -> double & { return dp[i * (act + 1) + k]; };
    DP(0, 0) = inf;

    const size_t pinned = std::min(n_pinned, act);
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k <= act; ++k) {
            if (DP(i, k) == -inf) {
                continue;
            }
            // the tail device keeps the pinned slots (nextn layers + output)
            const size_t k_begin = (i + 1 == n) ? std::min(k + pinned, act + 1) : k;
            for (size_t k2 = k_begin; k2 <= act; ++k2) {
                // d[i].free already accounts for the mmproj estimate
                const int64_t budget = (int64_t) d[i].free - d[i].extra
                                     - (pref_static[k2] - pref_static[k]);
                if (budget < 0) {
                    continue; // the static part does not fit on this device
                }
                const int64_t pool = pref_pool[k2] - pref_pool[k];
                const double ratio = pool > 0 ? (double) budget / (double) pool : inf;
                const double cand = std::min(DP(i, k), ratio);
                if (cand > DP(i + 1, k2)) {
                    DP(i + 1, k2) = cand;
                    back[(i + 1) * (act + 1) + k2] = (int64_t) k;
                }
            }
        }
    }

    if (DP(n, act) == -inf) {
        return {}; // no assignment leaves the static footprint inside the free VRAM
    }

    // backtrack the slot counts
    std::vector<size_t> counts(n, 0);
    size_t k = act;
    for (size_t i = n; i-- > 0;) {
        const int64_t pk = back[(i + 1) * (act + 1) + k];
        counts[i] = k - (size_t) pk;
        k = (size_t) pk;
    }

    size_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        d[i].layers = counts[i];
        d[i].base   = (size_t) ((pref_static[off + counts[i]] - pref_static[off])
                              + (pref_pool[off + counts[i]] - pref_pool[off]));
        d[i].pools  = 0;
        for (size_t kk = 0; kk < counts[i]; ++kk) {
            d[i].pools += slot_pool[(size_t) i_gpu_start + off + kk];
        }
        off += counts[i];
    }
    return counts;
}

} // namespace

void common_kvex_balance_vram(common_params & params,
                              llama_model_params & mparams,
                              const llama_context_params & cparams) {
    if (!params.kvex_balance_vram) {
        return;
    }
    if (mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        LOG_WRN("%s: not supported with the tensor split mode\n", __func__);
        return;
    }
    // take over only the default split (no explicit --tensor-split, no --fit)
    if (std::any_of(params.tensor_split, params.tensor_split + sizeof(params.tensor_split) / sizeof(params.tensor_split[0]), [](float x) { return x != 0.0f; })) {
        LOG_WRN("%s: the tensor split is set (explicit --tensor-split or --fit), keeping it\n", __func__);
        return;
    }

    // resolve the device list the same way the model loader does
    std::vector<ggml_backend_dev_t> gpus;
    std::vector<ggml_backend_dev_t> igpus;
    std::vector<ggml_backend_dev_t> rpc;
    if (mparams.devices == nullptr) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            switch (ggml_backend_dev_type(dev)) {
                case GGML_BACKEND_DEVICE_TYPE_CPU:
                case GGML_BACKEND_DEVICE_TYPE_ACCEL:
                    break;
                case GGML_BACKEND_DEVICE_TYPE_GPU: {
                    if (ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) == std::string("RPC")) {
                        rpc.push_back(dev);
                    } else {
                        // skip a device already present with the same device id
                        ggml_backend_dev_props props;
                        ggml_backend_dev_get_props(dev, &props);
                        auto it = std::find_if(gpus.begin(), gpus.end(), [&props](ggml_backend_dev_t d) {
                            ggml_backend_dev_props d_props;
                            ggml_backend_dev_get_props(d, &d_props);
                            if (props.device_id && d_props.device_id) {
                                return strcmp(props.device_id, d_props.device_id) == 0;
                            }
                            return false;
                        });
                        if (it == gpus.end()) {
                            gpus.push_back(dev);
                        }
                    }
                    break;
                }
                case GGML_BACKEND_DEVICE_TYPE_IGPU:
                    if (igpus.empty() || ggml_backend_dev_backend_reg(dev) == ggml_backend_dev_backend_reg(igpus.back())) {
                        igpus.push_back(dev);
                    }
                    break;
                default:
                    break;
            }
        }
    }

    std::vector<ggml_backend_dev_t> devs;
    if (mparams.devices != nullptr) {
        for (const ggml_backend_dev_t * d = mparams.devices; *d; ++d) {
            devs.push_back(*d);
        }
    } else {
        // same as the model loader: rpc servers first, igpus only when there is no discrete gpu
        devs.insert(devs.end(), rpc.begin(), rpc.end());
        devs.insert(devs.end(), gpus.begin(), gpus.end());
        if (gpus.empty()) {
            devs.insert(devs.end(), igpus.begin(), igpus.end());
        }
    }
    if (mparams.split_mode == LLAMA_SPLIT_MODE_NONE) {
        // the model loader keeps only the main device
        if (mparams.main_gpu < 0 || (size_t) mparams.main_gpu >= devs.size()) {
            return;
        }
        const auto dev = devs[(size_t) mparams.main_gpu];
        devs.clear();
        devs.push_back(dev);
    }
    if (devs.size() < 2) {
        return;
    }

    // keep every device of the loader's list, the tensor_split entries must align with it, so a
    // device without usable memory aborts the balance instead of being dropped
    std::vector<kvex_balance_dev> d;
    size_t total_free = 0;
    // the model loader moves the MTP block to the device with the most free VRAM, measured before
    // the weights are loaded, so it is the device with the most free VRAM here
    size_t mtp = 0;
    for (ggml_backend_dev_t dev : devs) {
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total == 0 || free == 0) {
            LOG_WRN("%s: device %s has no usable memory, keeping the default split\n", __func__, ggml_backend_dev_name(dev));
            return;
        }
        d.push_back({dev, free, total, 0, 0, 0, 0, 0});
        if (free > d[mtp].free) {
            mtp = d.size() - 1;
        }
        total_free += free;
    }
    const size_t n = d.size();
    if (n < 2) {
        return;
    }

    // the mmproj model loads on its own device after the split is decided: count the server's
    // estimate against that device so the balance leaves room for it (the MTP choice above uses
    // the raw free VRAM, the mmproj is not resident yet at that point)
    for (const auto & kv : params.mmproj_mem_usage) {
        for (auto & e : d) {
            if (e.dev == kv.first) {
                e.mmproj = kv.second;
                e.free   = e.free > kv.second ? e.free - kv.second : 0;
                LOG_INF("%s: mmproj estimate %zu MiB on %s\n", __func__, kv.second / 1048576, ggml_backend_dev_name(e.dev));
                break;
            }
        }
    }
    total_free = 0;
    for (const auto & e : d) {
        total_free += e.free;
    }

    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };
    gguf_context_ptr gguf_ctx(gguf_init_from_file(params.model.path.c_str(), gguf_params));
    if (!gguf_ctx) {
        LOG_WRN("%s: failed to open the model file, keeping the default split\n", __func__);
        return;
    }

    auto gguf_key_u32 = [&gguf_ctx](const std::string & key, uint32_t def) -> uint32_t {
        const int64_t id = gguf_find_key(gguf_ctx.get(), key.c_str());
        if (id < 0 || gguf_get_kv_type(gguf_ctx.get(), id) != GGUF_TYPE_UINT32) {
            return def;
        }
        return gguf_get_val_u32(gguf_ctx.get(), id);
    };

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        LOG_WRN("%s: no architecture in the model metadata, keeping the default split\n", __func__);
        return;
    }
    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    const std::string pfx = arch + ".";
    // some architectures nest the attention metadata under an "attention." sub-namespace
    auto gguf_key_attn_u32 = [&gguf_key_u32, &pfx](const char * key, uint32_t def) -> uint32_t {
        const uint32_t v = gguf_key_u32(pfx + "attention." + key, def);
        return v != def ? v : gguf_key_u32(pfx + key, def);
    };
    // without -c the context is created at the model's trained context; the per-stream cache size
    // is padded to 256 as in the context init
    const uint32_t n_seq = std::max<uint32_t>(1, cparams.n_seq_max);
    const uint32_t kv_ctx = cparams.n_ctx != 0 ? cparams.n_ctx : gguf_key_u32(pfx + "context_length", 0);
    if (kv_ctx == 0) {
        LOG_WRN("%s: cannot determine the context size, keeping the default split\n", __func__);
        return;
    }
    const uint32_t kv_size = GGML_PAD(kv_ctx / n_seq, 256);
    const int n_layer_all   = (int) gguf_key_u32(pfx + "block_count", 0);
    const int n_layer_raw   = (int) gguf_key_u32(pfx + "layer_count", 0);
    const int n_layer_nextn = (int) gguf_key_u32(pfx + "nextn_predict_layers", 0);
    // layer_count is not always stored: derive it, the nextn blocks are part of the block count
    const int n_layer = n_layer_raw != 0 ? n_layer_raw : n_layer_all - n_layer_nextn;
    if (n_layer_all <= 0 || n_layer <= 0 || n_layer_all < n_layer || n_layer_all - n_layer != n_layer_nextn) {
        LOG_WRN("%s: unexpected layer counts (all %d, main %d, nextn %d), keeping the default split\n",
                __func__, n_layer_all, n_layer, n_layer_nextn);
        return;
    }

    const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx.get());
    std::vector<size_t> layer_bytes((size_t) n_layer_all, 0);
    std::vector<char> is_attn((size_t) n_layer_all, 0);
    size_t output_bytes = 0;
    size_t kv_elems = 0; // n_head_kv * head_dim
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gguf_ctx.get(), i);
        if (name == nullptr) {
            continue;
        }
        if (strcmp(name, "output.weight") == 0) {
            output_bytes = gguf_get_tensor_size(gguf_ctx.get(), i);
            continue;
        }
        if (strncmp(name, "blk.", 4) != 0) {
            continue;
        }
        const char * num = name + 4;
        int il = 0;
        while (*num >= '0' && *num <= '9') {
            il = il * 10 + (*num - '0');
            ++num;
        }
        if (*num != '.' || il >= n_layer_all) {
            continue;
        }
        layer_bytes[(size_t) il] += gguf_get_tensor_size(gguf_ctx.get(), i);
        ++num;
        // the tensor name may carry a suffix (attn_v.weight)
        if (strncmp(num, "attn_v", 6) == 0 && (num[6] == '\0' || num[6] == '.')) {
            is_attn[(size_t) il] = 1;
            if (kv_elems == 0) {
                // attn_v is {n_embd, n_head_kv * head_dim}, possibly transposed
                const int64_t * ne = gguf_get_tensor_ne(gguf_ctx.get(), i);
                if (ne[0] > 1 && ne[1] > 1) {
                    kv_elems = (size_t) std::min(ne[0], ne[1]);
                }
            }
        }
    }
    if (kv_elems == 0) {
        // fused qkv: fall back to the metadata
        const uint32_t n_head_kv = gguf_key_attn_u32("head_count_kv", 0);
        const uint32_t key_len   = gguf_key_attn_u32("key_length", 0);
        if (n_head_kv > 0 && key_len > 0) {
            kv_elems = (size_t) n_head_kv * (size_t) key_len;
        }
    }
    if (kv_elems == 0) {
        LOG_WRN("%s: cannot determine the KV element count, keeping the default split\n", __func__);
        return;
    }

    // the recurrent (DeltaNet/SSM) state is a fixed per-layer cost (context-independent), allocated
    // on the layer's device as F32: rows x (n_embd_r + n_embd_s). only model it when the SSM keys are
    // present (hybrid architectures); the rows follow the cache init
    const uint32_t ssm_conv  = gguf_key_u32(pfx + "ssm.conv_kernel", 0);
    const uint32_t ssm_inner = gguf_key_u32(pfx + "ssm.inner_size", 0);
    const uint32_t ssm_state = gguf_key_u32(pfx + "ssm.state_size", 0);
    const uint32_t ssm_group = gguf_key_u32(pfx + "ssm.group_count", 0);
    const size_t ssm_rows = (size_t) n_seq * (size_t)(1 + cparams.n_rs_seq);
    const size_t ssm_layer = (ssm_state > 0 && ssm_inner > 0 && ssm_conv > 0)
        ? ((size_t) (ssm_conv - 1) * (size_t) (ssm_inner + 2 * ssm_group * ssm_state)
           + (size_t) ssm_state * (size_t) ssm_inner) * ssm_rows * 4
        : 0;

    // the dense raw pool formula, mirroring llama-kv-cache.cpp: the raw KV size of one attn layer
    // at the full context. the dense pool (gather-FA path) takes it per attn layer of the main
    // cache, the draft context's KV cache takes it per nextn layer in all cases
    const size_t bpt_k = cparams.type_k == GGML_TYPE_Q8_0 ? kv_elems / 32 * 34 : kv_elems * 2;
    const size_t bpt_v = cparams.type_v == GGML_TYPE_Q8_0 ? kv_elems / 32 * 34 : kv_elems * 2;
    const int block = params.kv_host_block_size > 0 ? params.kv_host_block_size : 1024;
    auto pool_cblk = [block](size_t bpt) {
        const int limit = (int) (65536 / bpt);
        for (int dd = block; dd >= 1; --dd) {
            if (block % dd == 0 && dd <= limit) {
                return dd;
            }
        }
        return 1;
    };
    const uint32_t cblk_k = (uint32_t) pool_cblk(bpt_k);
    const uint32_t cblk_v = (uint32_t) pool_cblk(bpt_v);
    const uint32_t pool_ctx_k = (kv_size + cblk_k - 1) / cblk_k * cblk_k;
    const uint32_t pool_ctx_v = (kv_size + cblk_v - 1) / cblk_v * cblk_v;
    const uint32_t n_stream = n_seq;
    const size_t kv_layer = (size_t) n_stream * ((size_t) pool_ctx_k * bpt_k + (size_t) pool_ctx_v * bpt_v);
    const size_t pool_layer = params.kvex_gather_fa && params.kvex_mat_streams > 0 ? kv_layer : 0;

    // gpu slots: [i_gpu_start, i_gpu_start + act_gpu_layers), slot n_layer_all is the output layer
    const int ngl = mparams.n_gpu_layers >= 0 ? mparams.n_gpu_layers : n_layer_all + 1;
    const int i_gpu_start = std::max(n_layer_all + 1 - ngl, 0);
    const int act_gpu_layers = std::min(ngl, n_layer_all + 1);
    if (act_gpu_layers <= 0) {
        return;
    }

    // the loader loads the MTP block only when it is requested: --spec-type draft-mtp sets
    // mparams.load_mtp, without it the nextn tensors are skipped and their bytes must not
    // be counted; granite-switch has a router instead of an MTP
    const int n_mtp_first = n_layer_all - n_layer_nextn;
    const bool mtp_loaded = mparams.load_mtp && n_layer_nextn > 0
                         && n_mtp_first >= i_gpu_start && arch != "graniteswitch";

    std::vector<size_t> slot((size_t) n_layer_all + 1, 0);
    std::vector<size_t> slot_pool((size_t) n_layer_all + 1, 0);
    for (int il = 0; il < n_layer_all; ++il) {
        slot[(size_t) il] = (mtp_loaded || il < n_mtp_first) ? layer_bytes[(size_t) il] : 0;
        if (il < n_layer) {
            if (is_attn[(size_t) il]) {
                // the main cache pools only the attn layers of the main block
                slot[(size_t) il] += pool_layer;
                slot_pool[(size_t) il] = pool_layer;
            } else {
                // the recurrent state of a DeltaNet layer, fixed per layer
                slot[(size_t) il] += ssm_layer;
            }
        }
    }
    slot[(size_t) n_layer_all] = output_bytes;

    // the model loader moves the MTP block (nextn layers + output) to the device with the most
    // free VRAM and the draft pool follows it, but only when the MTP block is loaded
    int64_t mtp_weights = 0;
    int64_t draft_pool  = 0;
    if (mtp_loaded) {
        for (int il = n_mtp_first; il < n_layer_all; ++il) {
            mtp_weights += (int64_t) layer_bytes[(size_t) il];
        }
        mtp_weights += (int64_t) output_bytes;
        draft_pool  = (int64_t) n_layer_nextn * (int64_t) kv_layer;
    }

    // the native FA materializes the q8_0 K/V to F16 in the compute buffer: one buffer per device
    // (reused across the device's attn layers via liveness) sized for the full ctx; the draft context
    // keeps its own buffer on the MTP device. the in-kernel dequant (kvex_fa_q8) removes it
    bool fa_q8 = false;
    if (params.kvex_fa_q8) {
        const uint32_t head_count    = gguf_key_attn_u32("head_count", 0);
        const uint32_t head_count_kv = gguf_key_attn_u32("head_count_kv", 0);
        const uint32_t key_length    = gguf_key_attn_u32("key_length", 0);
        // the runtime in-kernel dequant gate (fattn-common.cuh) requires q8_0 K/V;
        // keep this prediction aligned so the F16 buffer stays budgeted otherwise
        fa_q8 = cparams.type_k == GGML_TYPE_Q8_0 && cparams.type_v == GGML_TYPE_Q8_0 &&
            key_length == 256 && head_count_kv > 0 && head_count % head_count_kv == 0 && head_count / head_count_kv > 4;
    }
    const size_t f16_buf = fa_q8 ? 0
        : (cparams.type_k != GGML_TYPE_F16 ? (size_t) kv_size * kv_elems * 2 : 0)
        + (cparams.type_v != GGML_TYPE_F16 ? (size_t) kv_size * kv_elems * 2 : 0);
    if (draft_pool > 0 && f16_buf > 0) {
        bool nextn_attn = false;
        for (int il = n_mtp_first; il < n_layer_all; ++il) {
            if (is_attn[(size_t) il]) {
                nextn_attn = true;
                break;
            }
        }
        if (nextn_attn) {
            draft_pool += (int64_t) f16_buf;
        }
    }

    // the KV pools grow on demand and spill to RAM when the VRAM runs out (no cap), so only the
    // static footprint must fit: weights + SSM state + MTP + draft pool + F16 buffers
    int64_t total_static = (int64_t) draft_pool;
    for (int il = i_gpu_start; il < i_gpu_start + act_gpu_layers; ++il) {
        total_static += (int64_t) (slot[(size_t) il] - slot_pool[(size_t) il]);
    }
    const int64_t total_f16 = (int64_t) n * (int64_t) f16_buf;
    if (total_static + total_f16 >= (int64_t) total_free) {
        LOG_WRN("%s: the static footprint with the F16 buffers (%.2f GiB) does not fit the free VRAM (%.2f GiB), keeping the default split\n",
                __func__, (double) (total_static + total_f16) / 1073741824.0, (double) total_free / 1073741824.0);
        return;
    }

    // the pinned slots (nextn layers + output) stay on the tail device in the split bookkeeping
    size_t n_pinned = 1;
    if (mtp_loaded) {
        n_pinned = (size_t) n_layer_nextn + 1;
    }

    size_t pool_total = 0;
    for (int il = i_gpu_start; il < i_gpu_start + act_gpu_layers; ++il) {
        pool_total += slot_pool[(size_t) il];
    }

    // the context-init overhead is not predicted from the GGUF, it is reserved per device
    const size_t reserve = params.kvex_balance_reserve * 1024 * 1024;

    if (pool_total > 0) {
        // dynamic regime: equalize the pool exhaust context on every device (same spill point)
        auto counts = kvex_balance_solve_proportional(d, slot, slot_pool, i_gpu_start, act_gpu_layers,
                mtp_weights, draft_pool, mtp, f16_buf, reserve, n_pinned);
        if (counts.empty()) {
            LOG_WRN("%s: no split leaves the static footprint inside the free VRAM, keeping the default split\n", __func__);
            return;
        }
    } else {
        // no dense pool: equalize the free VRAM
        const size_t f_tgt = (size_t) ((total_free - (size_t) total_static - (size_t) total_f16) / n);
        kvex_balance_solve(d, slot, slot_pool, i_gpu_start, act_gpu_layers, f_tgt, mtp_weights, draft_pool, mtp, f16_buf, reserve, n_pinned);
    }

    // write the per-device layer counts: the model loader normalizes them and assigns contiguous blocks
    for (size_t i = 0; i < n; ++i) {
        params.tensor_split[i] = (float) d[i].layers;
    }

    LOG_INF("%s: Kvex VRAM balance (ctx %u, %s K / %s V, %u streams, KV %zu MiB per attn layer, F16 %zu MiB per device, reserve %zu MiB per device, SSM %zu MiB per DeltaNet layer, dense pool %s, objective %s):\n",
            __func__, kv_size, ggml_type_name(cparams.type_k), ggml_type_name(cparams.type_v), n_stream,
            kv_layer / 1048576, f16_buf / 1048576, params.kvex_balance_reserve, ssm_layer / 1048576, pool_layer > 0 ? "on" : "off",
            pool_total > 0 ? "equalize the pool exhaust context" : "equalize the free VRAM");
    size_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t free_expected = (int64_t) d[i].free - (int64_t) d[i].base - d[i].extra;
        const std::string range = d[i].layers > 0
            ? std::to_string(i_gpu_start + (int) off) + ".." + std::to_string(i_gpu_start + (int) off + (int) d[i].layers - 1)
            : "none";
        std::string cover = "n/a";
        if (d[i].pools > 0) {
            const double frac = (double) ((int64_t) d[i].free - d[i].extra
                                        - ((int64_t) d[i].base - (int64_t) d[i].pools)) / (double) d[i].pools;
            cover = std::to_string((long long) (frac * 100.0)) + "%";
        }
        LOG_INF("%s:   %s: %zu MiB total, %zu MiB free, %zu slots (%s), weights %zu MiB, pools %zu MiB, mtp %lld MiB, mmproj %zu MiB -> %lld MiB free expected, pools fit %s of the ctx\n",
                __func__,
                ggml_backend_dev_name(d[i].dev),
                d[i].total / 1048576,
                d[i].free / 1048576,
                d[i].layers,
                range.c_str(),
                (d[i].base - d[i].pools) / 1048576,
                d[i].pools / 1048576,
                (long long) (d[i].extra / 1048576),
                d[i].mmproj / 1048576,
                (long long) (free_expected / 1048576),
                cover.c_str());
        off += d[i].layers;
    }
    if (mtp_weights > 0) {
        LOG_INF("%s:   MTP block (weights %lld MiB + draft pool %lld MiB) on %s\n",
                __func__, (long long) (mtp_weights / 1048576), (long long) (draft_pool / 1048576), ggml_backend_dev_name(d[mtp].dev));
    }
}

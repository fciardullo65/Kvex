# Step 4.8 crash forensics - checkpoint (RESOLVED)

Crash: on-all run of step4_dump.exe, 2026-11-25 15:41:41, exit -1073741819 (0xC0000005).
Evidence: `D:\AI\llama.cpp\step4_crash.dmp` (2,146,413,938 B, classic MDMP, FullMemory).
All Step 4 work uncommitted on `feature/expert-stream`, HEAD `ccec6c466`.

## 0. ROOT CAUSE (settled, end-to-end proven)

x (arg2 of ggml_mul_mat_id) was NULL. The faulting call is the standard MoE path
built for the NO_ALLOC FIT context, whose expert weight tensors are always
nullptr in a streamed model:

1. `--moe-stream` -> `mparams.stream_moe_experts = params.moe_stream`
   (common/common.cpp:1747, common_fit_apply runs with the MAIN mparams)
2. fit model loader: `stream_moe_experts && is_streamed_moe_expert(name)` ->
   create_tensor returns nullptr for every `*_exps.weight`
   (llama-model-loader.cpp:1366-1372; is_streamed_moe_expert = name ends in
   "_exps.weight", :1135). Router (ffn_gate) and shexp tensors are NOT streamed.
3. fit context skips the engine: gate `cparams.moe_stream && !model.no_alloc()
   && ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT` (llama-context.cpp:621, FIX 15
   comment 617-620: "the no_alloc fit context never transfers").
   So moe_stream == nullptr in the fit graph.
4. build_moe_ffn: MOE_FILL gate (llama-graph.cpp:2358) does not fire; standard
   path runs; gate_up_exps null -> else branch ->
   `up = build_lora_mm_id(up_exps=nullptr, ...)` (llama-graph.cpp:2438)
5. build_lora_mm_id: `moe_cache == nullptr ? ggml_mul_mat_id(ctx0, w, cur_mm,
   ids) : ...` with w = nullptr -> AV on the first body read [rdx+38h] =
   x->nb[1] (ggml-base.dll+0x72330).

Evidence for each link:
- EXCEPTION_RECORD on stack at 0x97917BD430: code 0xC0000005,
  ExceptionAddress 0x7FFDD55E2330, NumberParameters 2,
  ExceptionInformation[0] = 0 (READ), [1] = 0x38 (AV data address)
  -> faulting data address 0x38 -> x (rdx) = NULL. Not use-after-free.
- Crash phase = init/fit (verified E8-byte-aligned stack chain):
  common_init_from_params+0x55 -> common_fit_apply+0x309/+0x1D ->
  common_fit_params+0x89 -> llama_init_from_model+0x466 -> llama.dll internal
  -> ggml-base ggml_mul_mat_id.
- CALL SITE: return address llama.dll+0x19A7C7 found on stack at 0x97917BD6A8
  (stackret.exe, FF15-aligned against the CURRENT .text). Disasm of
  build_lora_mm_id @0x19A760 (current binary): entry rsi=this, r15=w (arg2),
  r13=cur, r12=ids, rdi=slots (arg5); null branch (slots==null):
  rdx=r15=w, r8=rbx (cur_mm), r9=r12 (ids); `call [IAT 0x298048]` @0x19A7C1
  = ggml_mul_mat_id. IAT slot llama.dll+0x298048 = ggml_mul_mat_id
  (bscan of resolved addr 0x7FFDD55E2320: unique hit).
- "x = bank view" hypothesis EXCLUDED: all 18 "moe_stream." hits in the dump
  are llama.dll .rdata string literals (VA 0x7FFD8FF37538..0x7FFD8FF37570);
  zero live tensor-struct hits; run_layer names "moe_stream.ids" before its
  first mul_mat_id, a live run_layer frame would show the names.
- MOE_FILL fill-handler path excluded: after unregister it GGML_ABORTs
  (controlled), it cannot AV (llama-moe-cache.cpp:30-46).

### Fix (applied)

llama-graph.cpp build_moe_ffn, right after the MOE_FILL gate: when all four
expert tensors (up/gate/down/gate_up) are nullptr (streamed model, context
without the engine: no_alloc fit context, MTP draft context), emit a
placeholder `ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens)` named
"ffn_moe_out" and return it. Same allocation the MOE_FILL op produces in the
real context, so the fit measurement matches the real graph. The router
(logits/probs/topk/weights, built above) is kept, as in the real context.

Not fixed (by design, out of scope): nothing else. The MTP-draft-context case
also lands on the placeholder (previously it would have crashed identically if
ever reached with a streamed model).

## 1. Dump facts (verified, mdmp_stack.exe)

- code 0xC0000005, faulting thread tid=9160 (18 threads total)
- thread 9160: stack_base=0x979195B000 stack_size=0x15828 ctx_size=0x67F
- captured context = the SEH HANDLER context (ntdll+0x9F444), NOT the crash-time
  registers (rip=0x7FFE0E36F444 rsp=0x97917BA7D8 rbp=0x1F1FBAE2530 rax=0xF3)
- EXCEPTION_RECORD recovered from the stack at 0x97917BD430 (see section 0)
- MDMP format is settled (do NOT re-derive): dir entry 12 B =
  {u32 type, u32 size, u32 dataRva} (the earlier "{DataRva,Size,Type}" note was
  a field-order error). memory64 = stream type 9: [u64 n_ranges][u64
  mem_base_rva][n * {u64 base_va, u64 size}]; 1101 ranges, size 0x44E0,
  mem_base_rva=0x10D72, range0 va=0x7FFE0000. 12 streams, dirRva=0x20.
  Verified reference: D:\Temp\opencode\mdmp_stack.cpp.

## 2. Module bases (from dump, match disk DLLs)

| module          | base             | size     |
|-----------------|------------------|----------|
| ggml-base.dll   | 0x7FFDD5570000   | 0xAE000  |
| llama.dll       | 0x7FFD8FC80000   | 0x338000 |
| llama-common.dll| 0x7FFD8B460000   | 0x3CF000 |
| ggml.dll        | 0x7FFDDB5C0000   | 0x13000  |
| ggml-cuda.dll   | 0x7FFD79470000   | 0x5A28000|
| llama-kvex.dll  | 0x7FFDD5E80000   | 0x34000  |
| ggml-cpu.dll    | 0x7FFD8B2C0000   | 0x191000 |

Image identity PROOF: .text byte-diff disk vs dump = 0. Symbolizing from disk
DLLs is valid. NOTE: the first llama_disasm.txt was generated from a PRE-15:27
build (bytes at RVA 0x99E73 did not match the current DLL); it was REGENERATED
from the current llama.dll (93,377,474 B). All IAT/call-site work below uses
the regenerated file.

## 3. Faulting instruction (settled)

- RIP at fault = 0x7FFDD55E2330 = ggml-base.dll + 0x72330
- function @0x72320 = `ggml_mul_mat_id`; faulting instruction @0x72330:
  `mov rax,[rdx+38h]` = first body read; rdx = arg2 = x. READ fault.
- ggml_tensor layout (this fork): nb[1] @ 0x38. So the AV address 0x38 (from
  ExceptionInformation[1]) is x->nb[1] with x = NULL.
- Assert chain decoded 1:1 from source (ggml.c:3459-3483); binary assert line
  consts 3464/3465/3467 = exact source lines. The "16-line offset" hypothesis
  was REJECTED (source mtime predates the build; binary matches source).
- LATENT finding (independent): with y = cur {n_embd,T}, asserts 6 and 8 only
  pass for T=1; a prompt batch (T=512) would abort at assert 6 if reached.
  Upstream passes b with ne[1]=k (replicated cur_mm). Worth a look before
  prompt-path work.

## 4. Stack frames (verified, E8/FF15-aligned)

Crash-time chain (bottom -> top):
common_init_from_params+0x55 (llama-common 0xF1DF5) -> common_fit_apply
(0xF098D/0xF0C79) -> common_fit_params+0x89 (0x11C859) ->
llama_init_from_model+0x466 (0x17E3A6) -> llama.dll internal (0x19BD44,
0x19ACEF, 0x19CB7D region: build_moe_ffn / build_lora_mm_id) ->
llama.dll+0x19A7C7 (return of the faulting IAT call @0x19A7C1, found at stack
VA 0x97917BD6A8) -> ggml-base+0x72330 (fault).

stackret.exe also lists other module-pointer qwords in the stack window; the
frames above are the instruction-aligned ones.

## 5. Log state

- `results/on-all/console.log` (1400 B, UTF-16): ggml_cuda_init, 2 devices,
  CRASH line, minidump line. Tee-Object truncated all [MKS-DBG] lines.
  Phase now known from the stack (init/fit), not from the log.
- `results/FAILED.txt`: exit -1073741819 at 15:41:41.

## 6. Artifact inventory (D:\Temp\opencode)

| file               | status / usage |
|--------------------|----------------|
| mdmp_stack.cpp/.exe| VERIFIED MDMP parser, format source of truth. `<dmp> <tid> [window\|-m]` |
| memscan.cpp/.exe   | FIXED (dir entry field swap). `scan <dmp> <pat> [n]` \| `va <dmp> <VA> <len> [tensor]` \| `bscan <dmp> <hexbytes> [n]` |
| stackret.cpp/.exe  | NEW. Return-address finder: `<dmp> <dll> [dll2...]` (FF15-aligned scan) and `<dmp> --stack <VA> <len> <dll>...` (raw frame dump) |
| expfind.cpp/.exe   | PE export symbolizer. `expfind.exe <dll> <rva_hex>...` |
| dll_disasm.txt     | dumpbin /disasm of ggml-base.dll (abs = 0x180000000 + RVA) |
| llama_disasm.txt   | REGENERATED dumpbin /disasm of the CURRENT llama.dll (93.4 MB) |
| showreg.ps1        | print llama_disasm.txt lines with address in [Lo,Hi] (full 16-hex, 0x prefix) |
| extract.ps1        | RVA regions from dll_disasm.txt (`-Lo 0x.. -Hi 0x..`) |
| dirhex.ps1 / memdesc.ps1 | dir + memory64 descriptor hexdumps (format proof) |
| compile_stackret.ps1 / compile_memscan.ps1 / build_analyze.ps1 / compile_exp.ps1 | MSVC 14.44.35207 build scripts |
| chktext2.ps1       | PE section map + byte compare of an RVA region in a DLL on disk |

## 7. Next moves

1. REBUILD: `cmake --build build --target llama --config Release` then
   `cmake --build expert-stream/step4/harness/build --config Release`
   (POST_BUILD copies DLLs beside step4_dump.exe)
2. USER frees GPUs and runs:
   `powershell -NoProfile -ExecutionPolicy Bypass -File D:\AI\llama.cpp\expert-stream\step4\run_20_6.ps1 -Only on-all -MinFreeVramMib 26500`
3. on-all clean -> on-mixed + check_20_6.py -> declare 20.6 with real numbers
4. Optional (if it crashes again): handler now should also print
   ExceptionInformation[0..1] and save the 672 B ContextRecord - NOT yet done;
   this crash was fully resolvable from the existing handler + stack scan.

## 8. Commands (quick reference)

```
D:\Temp\opencode\mdmp_stack.exe D:\AI\llama.cpp\step4_crash.dmp 9160 -m
D:\Temp\opencode\stackret.exe D:\AI\llama.cpp\step4_crash.dmp <llama.dll> [ggml-base.dll]
D:\Temp\opencode\stackret.exe D:\AI\llama.cpp\step4_crash.dmp --stack 97917B0000 1B0000 <llama.dll> <ggml-base.dll>
D:\Temp\opencode\memscan.exe bscan D:\AI\llama.cpp\step4_crash.dmp <hexbytes>
powershell -NoProfile -ExecutionPolicy Bypass -File D:\Temp\opencode\showreg.ps1 -Lo 000000018019A700 -Hi 000000018019A960
```

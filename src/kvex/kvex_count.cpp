#include "ggml.h"
#include "kvex_byte_counter.h"

// T1 byte counter: single instance owned by ggml-base, compiled into the
// library. ggml-cuda.dll and llama-kvex.dll both link it, so both DLLs see
// the same counter. A function-local static in the header would be one
// instance per DLL.

namespace kvex {

ByteCounter & kvex_byte_counter() {
    static ByteCounter instance;
    return instance;
}

} // namespace kvex
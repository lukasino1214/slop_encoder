#pragma once

// SLOP_API marks what a shared build of slop_encoder exports. A static build (the default) needs nothing: CMake defines
// SLOP_SHARED for everything that links a shared slop::encoder, and SLOP_BUILDING while it builds the library itself.

#if defined(SLOP_SHARED)
    #if defined(_WIN32)
        #if defined(SLOP_BUILDING)
            #define SLOP_API __declspec(dllexport)
        #else
            #define SLOP_API __declspec(dllimport)
        #endif
    #else
        #define SLOP_API __attribute__((visibility("default")))
    #endif
#else
    #define SLOP_API
#endif

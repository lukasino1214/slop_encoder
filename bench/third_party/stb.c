// stb_image (Radiance .hdr only) and stb_image_write (PNG), compiled once without warnings.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_HDR
#define STBI_NO_THREAD_LOCALS
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

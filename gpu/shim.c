// The thin C edge between Blood and two C libraries, the CUDA driver and SDL3. No physics, no
// drawing: it moves bytes, starts kernels and reports events.
#include <SDL3/SDL.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// The few driver calls used, declared here so that building needs no CUDA toolkit.
typedef int CUresult;
typedef uint64_t CUdeviceptr;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
extern CUresult cuInit(unsigned), cuDeviceGet(int *, int), cuDeviceGetName(char *, int, int);
extern CUresult cuDevicePrimaryCtxRetain(void **, int), cuCtxSetCurrent(void *), cuCtxSynchronize(void);
extern CUresult cuModuleLoadDataEx(CUmodule *, const void *, unsigned, void *, void *);
extern CUresult cuModuleGetFunction(CUfunction *, CUmodule, const char *);
extern CUresult cuModuleGetGlobal_v2(CUdeviceptr *, size_t *, CUmodule, const char *);
extern CUresult cuMemAlloc_v2(CUdeviceptr *, size_t), cuMemFree_v2(CUdeviceptr);
extern CUresult cuMemsetD32_v2(CUdeviceptr, unsigned, size_t);
extern CUresult cuMemcpyHtoD_v2(CUdeviceptr, const void *, size_t), cuMemcpyDtoH_v2(void *, CUdeviceptr, size_t);
extern CUresult cuMemcpyDtoD_v2(CUdeviceptr, CUdeviceptr, size_t);
extern CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                               unsigned, void *, void **, void **);
extern CUresult cuGetErrorName(CUresult, const char **);

static const char ptx[] = {
#embed "kernels.ptx"
    , 0};

static CUmodule module;
static CUdeviceptr trap_word;
static CUresult failed;   // the first driver error, kept until asked for
static char card[128];

static void note(CUresult r) { if (r && !failed) failed = r; }

// Starts the driver and loads the kernels. 0 is success.
int32_t bf_gpu_open(void) {
    int device = 0;
    void *context = 0;
    size_t size = 0;
    note(cuInit(0));
    if (!failed) note(cuDeviceGet(&device, 0));
    if (!failed) note(cuDeviceGetName(card, sizeof card, device));
    if (!failed) note(cuDevicePrimaryCtxRetain(&context, device));
    if (!failed) note(cuCtxSetCurrent(context));
    if (!failed) note(cuModuleLoadDataEx(&module, ptx, 0, 0, 0));
    if (!failed) note(cuModuleGetGlobal_v2(&trap_word, &size, module, "bf_trap_code"));
    return failed;
}

// Writes the first driver error, if any, as text. Returns its length.
uint64_t bf_gpu_error(uint8_t *out, size_t room) {
    const char *name = "";
    if (failed) cuGetErrorName(failed, &name);
    size_t n = strlen(name);
    if (n > room) n = room;
    memcpy(out, name, n);
    return n;
}

uint64_t bf_gpu_name(uint8_t *out, size_t room) {
    size_t n = strlen(card);
    if (n > room) n = room;
    memcpy(out, card, n);
    return n;
}

uint64_t bf_gpu_kernel(const uint8_t *name, size_t len) {
    char text[64] = {0};
    CUfunction f = 0;
    if (len < sizeof text) memcpy(text, name, len);
    note(cuModuleGetFunction(&f, module, text));
    return (uint64_t)(uintptr_t)f;
}

uint64_t bf_gpu_alloc(uint64_t words) {
    CUdeviceptr p = 0;
    note(cuMemAlloc_v2(&p, words * 4));
    if (p) note(cuMemsetD32_v2(p, 0, words));
    return p;
}

void bf_gpu_free(uint64_t p) { if (p) note(cuMemFree_v2(p)); }
void bf_gpu_fill(uint64_t p, uint32_t value, uint64_t words) { note(cuMemsetD32_v2(p, value, words)); }
void bf_gpu_put(uint64_t to, const uint32_t *from, size_t words) { if (words) note(cuMemcpyHtoD_v2(to, from, words * 4)); }
void bf_gpu_get(uint32_t *to, size_t words, uint64_t from) { if (words) note(cuMemcpyDtoH_v2(to, from, words * 4)); }

// Here the answer is ready at once. In a browser it is not.
static uint64_t asked;
static uint32_t told, waiting;
void bf_gpu_ask(uint64_t at, uint64_t ticket) {
    asked = ticket;
    waiting = !failed;
    bf_gpu_get(&told, 1, at);
}
uint32_t bf_gpu_answer(uint64_t *ticket, uint32_t *word) {
    if (!waiting) return 0;
    waiting = 0;
    *ticket = asked;
    *word = told;
    return !failed;
}

// Runs a kernel at least `count` times. Every argument is eight bytes.
void bf_gpu_run(uint64_t kernel, uint64_t count, const uint64_t *args, size_t n) {
    void *at[32];
    if (failed || !count || n > 32) return;
    for (size_t i = 0; i < n; i++) at[i] = (void *)&args[i];
    note(cuLaunchKernel((CUfunction)(uintptr_t)kernel, (unsigned)((count + 255) / 256), 1, 1, 256, 1, 1, 0, 0, at, 0));
}

void bf_gpu_wait(void) { note(cuCtxSynchronize()); }

// The number of the check that failed inside a kernel, or 0.
uint32_t bf_gpu_trap(void) {
    uint32_t code = 0;
    if (!failed) note(cuMemcpyDtoH_v2(&code, trap_word, 4));
    return code;
}

// ── Window ──────────────────────────────────────────────────────────────────────────────────

static SDL_Window *window;
static SDL_Renderer *renderer;
static SDL_Texture *texture;
static int texture_w, texture_h;
static bool full;

int32_t bf_window_open(int32_t w, int32_t h) {
    SDL_SetAppMetadata("Bloodfall", "0.1.0", "bloodfall");
    if (!SDL_Init(SDL_INIT_VIDEO)) return 1;
    window = SDL_CreateWindow("Bloodfall", w, h, SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!window) return 2;
    renderer = SDL_CreateRenderer(window, 0);
    if (!renderer) return 3;
    SDL_SetRenderVSync(renderer, 1);
    SDL_StartTextInput(window);
    return 0;
}

uint64_t bf_window_error(uint8_t *out, size_t room) {
    const char *text = SDL_GetError();
    size_t n = strlen(text);
    if (n > room) n = room;
    memcpy(out, text, n);
    return n;
}

// The size in real pixels, packed as width << 32 | height.
uint64_t bf_window_size(void) {
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(window, &w, &h);
    return (uint64_t)(uint32_t)w << 32 | (uint32_t)h;
}

void bf_window_title(const uint8_t *text, size_t len) {
    char t[256] = {0};
    memcpy(t, text, len < 255 ? len : 255);
    SDL_SetWindowTitle(window, t);
}

void bf_window_full(void) { full = !full; SDL_SetWindowFullscreen(window, full); }

// Takes one event: what it is, a code, and a place in 0..1 of the window. 0 means none waiting.
// 1 quit, 2 character, 3 key down, 4 key up, 5 pointer down or dragged, 6 pointer up.
uint32_t bf_window_event(uint32_t *code, float *x, float *y) {
    SDL_Event e;
    int w = 1, h = 1;
    while (SDL_PollEvent(&e)) {
        SDL_GetWindowSize(window, &w, &h);
        switch (e.type) {
        case SDL_EVENT_QUIT:
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED: return 1;
        case SDL_EVENT_TEXT_INPUT: *code = (uint8_t)e.text.text[0]; return 2;
        case SDL_EVENT_KEY_DOWN: *code = e.key.key; return 3;
        case SDL_EVENT_KEY_UP: *code = e.key.key; return 4;
        case SDL_EVENT_WINDOW_FOCUS_LOST: *code = 0; return 6;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            if (e.button.button != SDL_BUTTON_LEFT) break;
            *x = e.button.x / w; *y = e.button.y / h; return 5;
        case SDL_EVENT_MOUSE_MOTION:
            if (!(e.motion.state & SDL_BUTTON_LMASK)) break;
            *x = e.motion.x / w; *y = e.motion.y / h; return 5;
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (e.button.button != SDL_BUTTON_LEFT) break;
            return 6;
        }
    }
    return 0;
}

// Copies a finished picture off the card and puts it on screen, waiting for the display.
int32_t bf_window_show(uint64_t pixels, uint32_t w, uint32_t h) {
    void *to = 0;
    int pitch = 0;
    if (!texture || texture_w != (int)w || texture_h != (int)h) {
        if (texture) SDL_DestroyTexture(texture);
        texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, (int)w, (int)h);
        if (!texture) return 1;
        texture_w = (int)w;
        texture_h = (int)h;
        SDL_SetTextureScaleMode(texture, SDL_SCALEMODE_LINEAR);
        SDL_SetTextureBlendMode(texture, SDL_BLENDMODE_NONE);
    }
    if (!SDL_LockTexture(texture, 0, &to, &pitch)) return 2;
    if (pitch == (int)w * 4) note(cuMemcpyDtoH_v2(to, pixels, (size_t)w * h * 4));
    else for (uint32_t y = 0; y < h; y++) note(cuMemcpyDtoH_v2((char *)to + (size_t)y * pitch, pixels + (uint64_t)y * w * 4, (size_t)w * 4));
    SDL_UnlockTexture(texture);
    SDL_RenderTexture(renderer, texture, 0, 0);
    SDL_RenderPresent(renderer);
    return 0;
}

void bf_window_close(void) { SDL_Quit(); }

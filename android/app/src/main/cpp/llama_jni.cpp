#include <jni.h>
#include <android/log.h>
#include <string>
#include <vector>
#include <mutex>

#define LOG_TAG "GraminTriageJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

#ifdef HAS_LLAMA_CPP
#include "llama.h"

static std::mutex g_llama_mutex;
static llama_model* g_model = nullptr;
static llama_context* g_ctx = nullptr;
static const llama_vocab* g_vocab = nullptr;

static void free_llama_locked() {
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_vocab = nullptr;
}
#endif

extern "C" JNIEXPORT jboolean JNICALL
Java_com_gramintriage_app_LlamaBridge_nativeIsCompiledWithLlama(JNIEnv*, jobject) {
#ifdef HAS_LLAMA_CPP
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_gramintriage_app_LlamaBridge_nativeLoadModel(
    JNIEnv* env, jobject, jstring modelPath, jint nThreads, jint nCtx) {
#ifdef HAS_LLAMA_CPP
    const char* path = env->GetStringUTFChars(modelPath, nullptr);
    std::lock_guard<std::mutex> lock(g_llama_mutex);
    free_llama_locked();

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;  // CPU-only for broad low-end Android compatibility
    g_model = llama_model_load_from_file(path, mparams);
    env->ReleaseStringUTFChars(modelPath, path);

    if (!g_model) {
        LOGE("Failed to load GGUF model");
        return JNI_FALSE;
    }

    g_vocab = llama_model_get_vocab(g_model);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(nCtx > 2048 ? nCtx : 2048);
    cparams.n_batch = 2048;
    cparams.n_ubatch = 512;
    cparams.n_threads = nThreads;
    cparams.n_threads_batch = nThreads;

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        LOGE("Failed to create llama_context");
        free_llama_locked();
        return JNI_FALSE;
    }
    LOGI("Loaded GGUF model successfully (ctx=%d, threads=%d)", nCtx, nThreads);
    return JNI_TRUE;
#else
    (void)env;
    (void)modelPath;
    (void)nThreads;
    (void)nCtx;
    return JNI_FALSE;
#endif
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_gramintriage_app_LlamaBridge_nativeInfer(
    JNIEnv* env, jobject, jstring prompt, jstring grammarText, jint maxTokens) {
#ifdef HAS_LLAMA_CPP
    std::lock_guard<std::mutex> lock(g_llama_mutex);
    if (!g_ctx || !g_model || !g_vocab) {
        return env->NewStringUTF("");
    }

    const char* prompt_cstr = env->GetStringUTFChars(prompt, nullptr);
    std::string prompt_str(prompt_cstr);
    env->ReleaseStringUTFChars(prompt, prompt_cstr);

    std::string grammar_str;
    if (grammarText != nullptr) {
        const char* g_cstr = env->GetStringUTFChars(grammarText, nullptr);
        if (g_cstr) {
            grammar_str = g_cstr;
            env->ReleaseStringUTFChars(grammarText, g_cstr);
        }
    }

    // Clear KV cache before each standalone triage assessment
    llama_memory_clear(llama_get_memory(g_ctx), true);

    std::vector<llama_token> tokens(prompt_str.size() + 16);
    int n_tokens = llama_tokenize(
        g_vocab,
        prompt_str.c_str(),
        static_cast<int32_t>(prompt_str.size()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        true,
        true
    );
    if (n_tokens < 0) {
        tokens.resize(static_cast<size_t>(-n_tokens));
        n_tokens = llama_tokenize(
            g_vocab,
            prompt_str.c_str(),
            static_cast<int32_t>(prompt_str.size()),
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            true,
            true
        );
    }
    tokens.resize(static_cast<size_t>(n_tokens));

    llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
    if (llama_decode(g_ctx, batch) != 0) {
        LOGE("llama_decode failed on prompt");
        return env->NewStringUTF("");
    }

    llama_sampler* sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (!grammar_str.empty()) {
        llama_sampler_chain_add(sampler, llama_sampler_init_grammar(g_vocab, grammar_str.c_str(), "root"));
    }
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

    std::string output;
    char buf[256];
    for (int i = 0; i < maxTokens; ++i) {
        llama_token next_tok = llama_sampler_sample(sampler, g_ctx, -1);
        if (llama_vocab_is_eog(g_vocab, next_tok)) {
            break;
        }
        int n_chars = llama_token_to_piece(g_vocab, next_tok, buf, sizeof(buf), 0, true);
        if (n_chars > 0) {
            output.append(buf, static_cast<size_t>(n_chars));
        }
        llama_batch next_batch = llama_batch_get_one(&next_tok, 1);
        if (llama_decode(g_ctx, next_batch) != 0) {
            break;
        }
    }
    llama_sampler_free(sampler);
    return env->NewStringUTF(output.c_str());
#else
    (void)prompt;
    (void)grammarText;
    (void)maxTokens;
    return env->NewStringUTF("");
#endif
}

extern "C" JNIEXPORT void JNICALL
Java_com_gramintriage_app_LlamaBridge_nativeUnload(JNIEnv*, jobject) {
#ifdef HAS_LLAMA_CPP
    std::lock_guard<std::mutex> lock(g_llama_mutex);
    free_llama_locked();
    llama_backend_free();
#endif
}

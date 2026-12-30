#include <jni.h>
#include <android/log.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>

#include "llama.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "ctrl_llama", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "ctrl_llama", __VA_ARGS__)

static std::mutex g_mutex;
static llama_model * g_model = nullptr;
static llama_context * g_ctx = nullptr;
static std::atomic<bool> g_stop{false};
static bool g_backend_ready = false;
static std::string g_backend = "cpu";
static int g_gpu_layers = 0;
static double g_prompt_tps = 0;
static double g_gen_tps = 0;
static int g_prompt_tokens = 0;
static int g_gen_tokens = 0;
static int g_kept_tokens = 0;
static std::vector<llama_token> g_cache;

static void clear_cache_locked() {
    g_cache.clear();
    g_kept_tokens = 0;
    if (g_ctx) {
        llama_memory_clear(llama_get_memory(g_ctx), true);
    }
}

static long read_rss_bytes() {
    FILE * f = fopen("/proc/self/statm", "r");
    if (!f) return 0;
    long pages = 0;
    long rss = 0;
    if (fscanf(f, "%ld %ld", &pages, &rss) != 2) {
        fclose(f);
        return 0;
    }
    fclose(f);
    return rss * sysconf(_SC_PAGESIZE);
}

static void unload_locked() {
    g_cache.clear();
    g_kept_tokens = 0;
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
}

static bool decode_tokens(const std::vector<llama_token> & tokens, int start_pos, bool last_logits) {
    const int n_batch = (int) llama_n_batch(g_ctx);
    const int n = (int) tokens.size();
    llama_batch_ext * batch = llama_batch_ext_init(g_ctx);
    int offset = 0;
    while (offset < n) {
        llama_batch_ext_clear(batch);
        const int chunk = std::min(n_batch, n - offset);
        for (int i = 0; i < chunk; ++i) {
            const int idx = llama_batch_ext_add_token(batch, 0, tokens[offset + i]);
            if (idx < 0) {
                llama_batch_ext_free(batch);
                return false;
            }
            llama_pos pos = start_pos + offset + i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            const bool want = last_logits && (offset + i == n - 1);
            llama_batch_ext_set_output_logits(batch, idx, want);
        }
        if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            llama_batch_ext_free(batch);
            return false;
        }
        offset += chunk;
    }
    llama_batch_ext_free(batch);
    return true;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeInit(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_backend_ready) {
        llama_backend_init();
        g_backend_ready = true;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeLoad(
        JNIEnv * env, jobject, jstring jpath, jint nCtx, jint nThreads, jint nGpuLayers) {
    const char * path = env->GetStringUTFChars(jpath, nullptr);
    std::lock_guard<std::mutex> lock(g_mutex);
    unload_locked();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = nGpuLayers;
    g_model = llama_model_load_from_file(path, mparams);
    env->ReleaseStringUTFChars(jpath, path);
    if (!g_model) {
        LOGE("failed to load model");
        return JNI_FALSE;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = nCtx > 0 ? (uint32_t) nCtx : 4096;
    cparams.n_batch = cparams.n_ctx < 512 ? cparams.n_ctx : 512;
    cparams.n_threads = nThreads > 0 ? nThreads : 4;
    cparams.n_threads_batch = cparams.n_threads;
    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        llama_model_free(g_model);
        g_model = nullptr;
        LOGE("failed to create context");
        return JNI_FALSE;
    }
    g_gpu_layers = nGpuLayers;
#ifdef CTRL_LLAMA_VULKAN
    g_backend = nGpuLayers > 0 ? "vulkan" : "cpu";
#else
    g_backend = "cpu";
#endif
    LOGI("model loaded ctx=%u threads=%d gpu_layers=%d backend=%s",
         cparams.n_ctx, cparams.n_threads, nGpuLayers, g_backend.c_str());
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeUnload(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    unload_locked();
}

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeIsLoaded(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_model && g_ctx ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeStop(JNIEnv *, jobject) {
    g_stop.store(true);
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeRssBytes(JNIEnv *, jobject) {
    return (jlong) read_rss_bytes();
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeBackend(JNIEnv * env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return env->NewStringUTF(g_backend.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeLastStats(JNIEnv * env, jobject) {
    char buf[192];
    snprintf(buf, sizeof(buf),
             "prompt_tokens=%d kept=%d gen_tokens=%d prompt_tps=%.2f gen_tps=%.2f backend=%s gpu_layers=%d",
             g_prompt_tokens, g_kept_tokens, g_gen_tokens, g_prompt_tps, g_gen_tps, g_backend.c_str(), g_gpu_layers);
    return env->NewStringUTF(buf);
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeApplyTemplate(
        JNIEnv * env, jobject, jobjectArray roles, jobjectArray contents) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model) return env->NewStringUTF("");
    const jsize n = env->GetArrayLength(roles);
    std::vector<std::string> role_store(n);
    std::vector<std::string> content_store(n);
    std::vector<llama_chat_message> chat(n);
    for (jsize i = 0; i < n; ++i) {
        auto jrole = (jstring) env->GetObjectArrayElement(roles, i);
        auto jcontent = (jstring) env->GetObjectArrayElement(contents, i);
        const char * role = env->GetStringUTFChars(jrole, nullptr);
        const char * content = env->GetStringUTFChars(jcontent, nullptr);
        role_store[i] = role ? role : "user";
        content_store[i] = content ? content : "";
        env->ReleaseStringUTFChars(jrole, role);
        env->ReleaseStringUTFChars(jcontent, content);
        env->DeleteLocalRef(jrole);
        env->DeleteLocalRef(jcontent);
        chat[i].role = role_store[i].c_str();
        chat[i].content = content_store[i].c_str();
    }
    const char * tmpl = llama_model_chat_template(g_model, nullptr);
    if (!tmpl) return env->NewStringUTF("");
    int32_t need = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, nullptr, 0);
    if (need < 0) return env->NewStringUTF("");
    std::vector<char> buf(need + 8);
    int32_t wrote = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, buf.data(), (int32_t) buf.size());
    if (wrote < 0) return env->NewStringUTF("");
    return env->NewStringUTF(std::string(buf.data(), wrote).c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_sevin_ctrl_inference_LlamaNative_nativeGenerate(
        JNIEnv * env, jobject, jstring jprompt, jstring jgrammar,
        jint maxTokens, jfloat temperature, jobject callback) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_prompt_tps = 0;
    g_gen_tps = 0;
    g_prompt_tokens = 0;
    g_gen_tokens = 0;
    if (!g_model || !g_ctx) {
        return env->NewStringUTF("");
    }
    g_stop.store(false);

    const char * prompt = env->GetStringUTFChars(jprompt, nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    const int32_t prompt_len = (int32_t) strlen(prompt);
    int n_tokens = llama_tokenize(vocab, prompt, prompt_len, nullptr, 0, true, true);
    if (n_tokens < 0) n_tokens = -n_tokens;
    std::vector<llama_token> tokens(n_tokens);
    n_tokens = llama_tokenize(vocab, prompt, prompt_len, tokens.data(), (int32_t) tokens.size(), true, true);
    env->ReleaseStringUTFChars(jprompt, prompt);
    if (n_tokens < 0) {
        LOGE("tokenize failed");
        return env->NewStringUTF("");
    }
    tokens.resize(n_tokens);
    const int n_ctx = (int) llama_n_ctx(g_ctx);
    if (n_tokens >= n_ctx - 8) {
        const int keep = n_ctx - 8;
        tokens.erase(tokens.begin(), tokens.end() - keep);
        n_tokens = (int) tokens.size();
    }

    int n_keep = 0;
    const int prefix_limit = std::min((int) g_cache.size(), std::max(n_tokens - 1, 0));
    while (n_keep < prefix_limit && g_cache[n_keep] == tokens[n_keep]) {
        n_keep++;
    }
    llama_memory_t mem = llama_get_memory(g_ctx);
    if (n_keep > 0) {
        if (!llama_memory_seq_rm(mem, 0, n_keep, -1)) {
            llama_memory_clear(mem, true);
            g_cache.clear();
            n_keep = 0;
        }
    } else {
        llama_memory_clear(mem, true);
        g_cache.clear();
    }
    llama_perf_context_reset(g_ctx);

    std::vector<llama_token> fresh(tokens.begin() + n_keep, tokens.end());
    const auto prompt_start = std::chrono::steady_clock::now();
    if (!decode_tokens(fresh, n_keep, true)) {
        LOGE("prompt decode failed");
        clear_cache_locked();
        return env->NewStringUTF("");
    }
    const auto prompt_end = std::chrono::steady_clock::now();
    const double prompt_ms = std::chrono::duration<double, std::milli>(prompt_end - prompt_start).count();
    const int decoded = (int) fresh.size();
    g_kept_tokens = n_keep;
    g_prompt_tokens = decoded;
    g_prompt_tps = prompt_ms > 0 ? (decoded * 1000.0 / prompt_ms) : 0;
    g_cache = tokens;

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    if (jgrammar) {
        const char * grammar = env->GetStringUTFChars(jgrammar, nullptr);
        if (grammar && grammar[0]) {
            llama_sampler * grm = llama_sampler_init_grammar(vocab, grammar, "root");
            if (grm) llama_sampler_chain_add(smpl, grm);
        }
        env->ReleaseStringUTFChars(jgrammar, grammar);
    }
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temperature > 0 ? temperature : 0.2f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    jmethodID onToken = nullptr;
    if (callback) {
        jclass cbClass = env->GetObjectClass(callback);
        onToken = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V");
    }

    std::string out;
    llama_pos n_past = n_tokens;
    const int limit = maxTokens > 0 ? maxTokens : 256;
    const auto gen_start = std::chrono::steady_clock::now();
    for (int i = 0; i < limit; ++i) {
        if (g_stop.load()) break;
        llama_token tok = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;
        char piece[256];
        int n = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
        if (n > 0) {
            std::string chunk(piece, piece + n);
            out += chunk;
            if (onToken) {
                jstring jchunk = env->NewStringUTF(chunk.c_str());
                env->CallVoidMethod(callback, onToken, jchunk);
                env->DeleteLocalRef(jchunk);
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                    break;
                }
            }
        }
        std::vector<llama_token> next{tok};
        if (!decode_tokens(next, n_past, true)) {
            clear_cache_locked();
            break;
        }
        g_cache.push_back(tok);
        n_past += 1;
        g_gen_tokens += 1;
    }
    const auto gen_end = std::chrono::steady_clock::now();
    const double gen_ms = std::chrono::duration<double, std::milli>(gen_end - gen_start).count();
    g_gen_tps = (gen_ms > 0 && g_gen_tokens > 0) ? (g_gen_tokens * 1000.0 / gen_ms) : 0;

    llama_sampler_free(smpl);
    return env->NewStringUTF(out.c_str());
}

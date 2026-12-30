package dev.sevin.ctrl.inference

data class CatalogModel(
    val id: String,
    val title: String,
    val fileName: String,
    val url: String,
    val sha256: String,
    val sizeBytes: Long,
    val note: String,
)

object ModelCatalog {
    val recommended: List<CatalogModel> = listOf(
        CatalogModel(
            id = "qwen3-1.7b-q4",
            title = "Qwen3 1.7B Instruct Q4_K_M",
            fileName = "Qwen3-1.7B-Q4_K_M.gguf",
            url = "https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
            sha256 = "d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5",
            sizeBytes = 1282439264L,
            note = "Small instruct model for phone control.",
        ),
        CatalogModel(
            id = "qwen25-1.5b-q4",
            title = "Qwen2.5 1.5B Instruct Q4_K_M",
            fileName = "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            url = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            sha256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
            sizeBytes = 1117320736L,
            note = "Smaller download. Good first model on the phone.",
        ),
        CatalogModel(
            id = "qwen25-3b-q4",
            title = "Qwen2.5 3B Instruct Q4_K_M",
            fileName = "qwen2.5-3b-instruct-q4_k_m.gguf",
            url = "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
            sha256 = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
            sizeBytes = 2104932768L,
            note = "Larger instruct model. Needs more RAM.",
        ),
    )

    fun byId(id: String): CatalogModel? = recommended.firstOrNull { it.id == id }

    fun shaMatches(expected: String, actual: String): Boolean {
        return expected.equals(actual.trim(), ignoreCase = true) && expected.length == 64
    }
}

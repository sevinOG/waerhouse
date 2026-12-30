package dev.sevin.ctrl.agent

object HfLinks {
    fun apiUrl(repo: String): String =
        "https://huggingface.co/api/models/${repo.trim().trim('/')}"

    fun resolveUrl(repo: String, file: String): String =
        "https://huggingface.co/${repo.trim().trim('/')}/resolve/main/${file.trim().trimStart('/')}"

    fun isHuggingFace(url: String): Boolean {
        val value = url.lowercase()
        return value.contains("huggingface.co/")
    }
}

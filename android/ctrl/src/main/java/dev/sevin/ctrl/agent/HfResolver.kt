package dev.sevin.ctrl.agent

import org.json.JSONObject

object HfResolver {
    fun repoFromUrl(url: String): String? {
        val trimmed = url.trim()
        val marker = "huggingface.co/"
        val idx = trimmed.lowercase().indexOf(marker)
        if (idx < 0) return null
        val rest = trimmed.substring(idx + marker.length).trim('/')
        val parts = rest.split('/').filter { it.isNotBlank() }
        if (parts.size < 2) return null
        if (parts[0] == "api" || parts[0] == "models") return null
        return "${parts[0]}/${parts[1]}"
    }

    fun fileFromUrl(url: String): String? {
        val trimmed = url.trim()
        val markers = listOf("/resolve/main/", "/blob/main/", "/resolve/master/", "/blob/master/")
        for (marker in markers) {
            val idx = trimmed.indexOf(marker)
            if (idx >= 0) {
                return trimmed.substring(idx + marker.length).substringBefore('?').ifBlank { null }
            }
        }
        return null
    }

    fun pickSibling(apiJson: String, wanted: String): String? {
        val root = JSONObject(apiJson)
        val siblings = root.optJSONArray("siblings") ?: return null
        val names = mutableListOf<String>()
        for (i in 0 until siblings.length()) {
            val name = siblings.optJSONObject(i)?.optString("rfilename").orEmpty()
            if (name.isNotBlank()) names += name
        }
        if (wanted.isNotBlank()) {
            names.firstOrNull { it.equals(wanted, true) || it.endsWith("/$wanted") }?.let { return it }
            names.firstOrNull { it.contains(wanted, true) }?.let { return it }
        }
        return names.firstOrNull { it.endsWith(".gguf", true) } ?: names.firstOrNull()
    }

    fun downloadUrl(url: String, filename: String, apiJson: String? = null): String {
        val existingFile = fileFromUrl(url)
        val repo = repoFromUrl(url)
        val file = existingFile
            ?: filename.ifBlank { null }
            ?: apiJson?.let { pickSibling(it, filename) }
        if (repo != null && !file.isNullOrBlank()) return HfLinks.resolveUrl(repo, file)
        if (url.contains("/blob/")) return url.replace("/blob/", "/resolve/")
        return url
    }
}

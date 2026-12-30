package dev.sevin.ctrl.inference

import android.content.Context
import java.io.File

class ModelStore(context: Context) {
    private val app = context.applicationContext
    private val dir = File(app.filesDir, "models").apply { mkdirs() }
    private val importedDir = GgufFiles.importDir(app)

    fun fileFor(model: CatalogModel): File = File(dir, model.fileName)

    fun importedFile(name: String): File {
        val safe = name.substringAfterLast('/').ifBlank { "imported.gguf" }
        return File(importedDir, safe)
    }

    fun installed(): List<File> =
        (dir.listFiles()?.toList().orEmpty() + importedDir.listFiles()?.toList().orEmpty())
            .filter { it.isFile && it.name.endsWith(".gguf", true) && it.length() > 0 }
            .distinctBy { it.absolutePath }
            .sortedBy { it.name }

    fun pathForSelection(modelId: String, importedPath: String): String {
        val catalog = ModelCatalog.byId(modelId)
        if (catalog != null) {
            val file = fileFor(catalog)
            if (file.isFile && file.length() > 0) return file.absolutePath
        }
        if (importedPath.startsWith("/") && File(importedPath).isFile) return importedPath
        return installed().firstOrNull()?.absolutePath.orEmpty()
    }

    fun ready(modelId: String, importedPath: String): Boolean =
        pathForSelection(modelId, importedPath).isNotBlank()
}

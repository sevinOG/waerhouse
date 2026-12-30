package dev.sevin.ctrl.a11y

data class TargetCandidate(
    val packageName: String,
    val viewId: String? = null,
    val className: String = "",
    val text: String? = null,
    val hint: String? = null,
    val contentDescription: String? = null,
    val bounds: Bounds = Bounds(0, 0, 0, 0),
    val editable: Boolean = false,
    val focused: Boolean = false,
)

/**
 * Re-finds a feed node after the live tree has moved, for example when the IME opens.
 * Matching never crosses package boundaries.
 */
object TargetResolver {
    @Volatile
    var CTRL_PACKAGE = "dev.sevin.ctrl"

    fun bindHostPackage(packageName: String) {
        val value = packageName.trim()
        if (value.isNotEmpty()) CTRL_PACKAGE = value
    }

    fun iou(a: Bounds, b: Bounds): Float {
        val left = maxOf(a.left, b.left)
        val top = maxOf(a.top, b.top)
        val right = minOf(a.right, b.right)
        val bottom = minOf(a.bottom, b.bottom)
        val inter = (right - left).coerceAtLeast(0) * (bottom - top).coerceAtLeast(0)
        if (inter <= 0) return 0f
        val union = a.width * a.height + b.width * b.height - inter
        return if (union <= 0) 0f else inter.toFloat() / union.toFloat()
    }

    fun resolve(
        wanted: TargetCandidate,
        candidates: List<TargetCandidate>,
        packageName: String,
        editableOnly: Boolean = false,
    ): TargetCandidate? {
        if (packageName == CTRL_PACKAGE || wanted.packageName == CTRL_PACKAGE) return null
        val pool = candidates.filter { candidate ->
            candidate.packageName == packageName &&
                candidate.packageName != CTRL_PACKAGE &&
                (!editableOnly || candidate.editable)
        }
        if (pool.isEmpty()) return null

        val scored = pool.map { it to score(wanted, it) }
            .filter { it.second > 0f }
            .sortedByDescending { it.second }
        val best = scored.firstOrNull() ?: return null
        if (best.second < MIN_SCORE) return null
        return best.first
    }

    fun resolveEditable(
        wanted: TargetCandidate?,
        candidates: List<TargetCandidate>,
        packageName: String,
    ): TargetCandidate? {
        if (wanted != null) {
            resolve(wanted, candidates, packageName, editableOnly = true)?.let { return it }
        }
        val focused = candidates.filter {
            it.packageName == packageName && it.packageName != CTRL_PACKAGE && it.editable && it.focused
        }
        if (focused.size == 1) return focused.single()
        val editables = candidates.filter {
            it.packageName == packageName && it.packageName != CTRL_PACKAGE && it.editable
        }
        return editables.singleOrNull()
    }

    private fun score(wanted: TargetCandidate, candidate: TargetCandidate): Float {
        var score = 0f
        if (!wanted.viewId.isNullOrBlank() && wanted.viewId == candidate.viewId) score += 5f
        if (wanted.className.isNotBlank() && shortClass(wanted.className) == shortClass(candidate.className)) {
            score += 2f
        }
        if (sameText(wanted.hint, candidate.hint) || sameText(wanted.text, candidate.text) ||
            sameText(wanted.hint, candidate.text) || sameText(wanted.text, candidate.hint)
        ) {
            score += 2.5f
        }
        if (sameText(wanted.contentDescription, candidate.contentDescription)) score += 1.5f
        val overlap = iou(wanted.bounds, candidate.bounds)
        score += overlap * 3f
        if (wanted.editable && candidate.editable) score += 1f
        if (overlap == 0f && wanted.viewId.isNullOrBlank() &&
            !sameText(wanted.hint, candidate.hint) && !sameText(wanted.text, candidate.text)
        ) {
            return 0f
        }
        return score
    }

    private fun sameText(a: String?, b: String?): Boolean {
        if (a.isNullOrBlank() || b.isNullOrBlank()) return false
        return a.trim().equals(b.trim(), ignoreCase = true)
    }

    private fun shortClass(name: String): String = name.substringAfterLast('.')

    private const val MIN_SCORE = 2.5f
}

package dev.sevin.ctrl.inference

import java.io.File
import java.io.InputStream
import java.security.MessageDigest

object Sha256 {
    fun of(file: File): String = file.inputStream().use { of(it) }

    fun of(input: InputStream): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(1024 * 256)
        while (true) {
            val n = input.read(buf)
            if (n <= 0) break
            digest.update(buf, 0, n)
        }
        return digest.digest().joinToString("") { b -> "%02x".format(b) }
    }
}

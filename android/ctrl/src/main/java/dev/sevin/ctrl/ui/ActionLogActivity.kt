package dev.sevin.ctrl.ui

import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.R

class ActionLogActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_action_log)
        val log = CtrlApp.instance.runtime.log
        findViewById<TextView>(R.id.logText).text = log.read()
        findViewById<Button>(R.id.btnClear).setOnClickListener {
            log.clear()
            findViewById<TextView>(R.id.logText).text = log.read()
        }
    }
}

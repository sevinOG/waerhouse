package dev.sevin.ctrl.agent

object AutoApprove {
    fun shouldSkipConfirm(
        kind: RiskKind,
        autoApproveActions: Boolean,
        autoApprovePayments: Boolean,
    ): Boolean {
        if (kind == RiskKind.NONE || kind == RiskKind.PASSWORD) return false
        if (!autoApproveActions) return false
        if (kind == RiskKind.PAY) return autoApprovePayments
        return true
    }
}

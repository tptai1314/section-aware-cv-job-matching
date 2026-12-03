-- 002_explain_actionable_tip.sql
-- Store role-aware actionable_tip in cached AI match explanations (UC-44.05)

ALTER TABLE ai.match_explanations
    ADD COLUMN IF NOT EXISTS actionable_tip TEXT;

// Fixed, project-independent ESLint flat config for the AI-impact study.
// NEVER edit between runs; lint-count changes must reflect code changes, not
// rule changes. Applies @typescript-eslint's recommended ruleset to TS/TSX only.
import tseslint from "typescript-eslint";

export default tseslint.config({
  files: ["**/*.ts", "**/*.tsx"],
  extends: [...tseslint.configs.recommended],
});

module.exports = {
  root: true,
  env: { browser: true, es2022: true, node: true },
  parser: "@typescript-eslint/parser",
  parserOptions: { ecmaVersion: "latest", sourceType: "module", ecmaFeatures: { jsx: true } },
  plugins: ["react-hooks"],
  extends: ["eslint:recommended", "plugin:react-hooks/recommended"],
  ignorePatterns: ["dist/", "src-tauri/", "node_modules/"],
  rules: {
    // tsconfig checks names, locals and parameters with TypeScript's type/value namespaces.
    "no-undef": "off",
    "no-unused-vars": "off",
  },
};

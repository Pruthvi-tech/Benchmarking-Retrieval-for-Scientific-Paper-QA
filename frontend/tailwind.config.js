/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        scholar: {
          bg: "#F4F3ED",
          surface: "#FFFEFA",
          accent: "#287963",
          "accent-dark": "#1F614F",
          ink: "#283B35",
          muted: "#748079",
          border: "#DCE1D8",
          tint: "#E6F1E9",
        },
      },
      fontFamily: {
        serif: ["Georgia", "Cambria", "Times New Roman", "Times", "serif"],
        sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
    },
  },
  plugins: [],
};

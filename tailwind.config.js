/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ['./templates/**/*.html'],
  theme: {
    extend: {
      fontWeight: {
        '500': '500',
        '600': '600',
      },
    },
  },
  plugins: [],
}

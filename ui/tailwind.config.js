/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        pixel: ['"Press Start 2P"', 'monospace'],
        mono: ['"Share Tech Mono"', 'monospace'],
        sans: ['"Share Tech Mono"', 'monospace'],
      },
      colors: {
        px: {
          bg:       '#f0ece0',   // warm cream
          paper:    '#faf8f2',   // near-white card bg
          border:   '#c8bfa0',   // tan border
          ink:      '#1a1207',   // near-black text
          muted:    '#7a6e58',   // muted tan
          blue:     '#1a5cff',   // bright pixel blue
          cyan:     '#00c8d4',   // bright cyan
          green:    '#00b86e',   // pixel green
          yellow:   '#f5c400',   // bright amber
          orange:   '#ff7043',   // pixel orange
          red:      '#e8003a',   // pixel red
          purple:   '#9000d4',   // vivid purple
          grid:     '#e0dace',   // grid line color
        },
      },
      boxShadow: {
        pixel: '4px 4px 0 0 #1a1207',
        'pixel-sm': '2px 2px 0 0 #1a1207',
        'pixel-blue': '4px 4px 0 0 #1a5cff',
        'pixel-green': '4px 4px 0 0 #00b86e',
        'pixel-red': '4px 4px 0 0 #e8003a',
        'pixel-yellow': '4px 4px 0 0 #f5c400',
      },
      borderWidth: {
        3: '3px',
      },
      animation: {
        'blink': 'blink 1s step-end infinite',
        'slide-in': 'slideIn 0.15s steps(4) forwards',
        'fade-in': 'fadeIn 0.2s ease-out',
        'scan': 'scan 3s linear infinite',
      },
      keyframes: {
        blink: {
          '0%, 100%': { opacity: '1' },
          '50%': { opacity: '0' },
        },
        slideIn: {
          '0%': { transform: 'translateY(-6px)', opacity: '0' },
          '100%': { transform: 'translateY(0)', opacity: '1' },
        },
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        scan: {
          '0%': { backgroundPosition: '0 0' },
          '100%': { backgroundPosition: '0 32px' },
        },
      },
    },
  },
  plugins: [],
}

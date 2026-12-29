import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8501',
      '/health': 'http://127.0.0.1:8501',
      '/brand': 'http://127.0.0.1:8501',
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 600,
    rollupOptions: {
      output: {
        manualChunks: {
          'charts-tv': ['lightweight-charts'],
          'charts-recharts': ['recharts'],
          icons: ['lucide-react'],
        },
      },
    },
  },
});

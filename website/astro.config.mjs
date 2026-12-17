import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://iiinno.github.io',
  base: '/OpenHinoVoice',
  output: 'static',
  build: {
    assets: '_astro',
  },
});

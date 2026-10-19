import { defineConfig } from 'vitepress'
import { tabsMarkdownPlugin } from 'vitepress-plugin-tabs'
import { mathjaxPlugin } from './mathjax-plugin'
import { juliaReplTransformer } from './julia-repl-transformer'
import footnote from "markdown-it-footnote";
import path from 'path'

const mathjax = mathjaxPlugin()

function getBaseRepository(base: string): string {
  if (!base || base === '/') return '/';
  const parts = base.split('/').filter(Boolean);
  return parts.length > 0 ? `/${parts[0]}/` : '/';
}

const baseTemp = {
  base: '/',// TODO: replace this in makedocs!
}

const navTemp = {
  nav: [],
}

const nav = [
  ...navTemp.nav,
  {
    component: 'VersionPicker'
  }
]

// https://vitepress.dev/reference/site-config
export default defineConfig({
  base: '/',// TODO: replace this in makedocs!
  title: 'VlasovDG.jl',
  description: 'Documentation for VlasovDG.jl',
  lastUpdated: true,
  cleanUrls: true,
  outDir: '../1', // This is required for MarkdownVitepress to work correctly...
  head: [
    ['meta', { name: 'robots', content: 'noindex, nofollow' }],
    
    ['script', {src: `${getBaseRepository(baseTemp.base)}versions.js`}],
    // ['script', {src: '/versions.js'], for custom domains, I guess if deploy_url is available.
    ['script', {src: `${baseTemp.base}siteinfo.js`}],
    
  ],
  
  markdown: {
    component: { inlineTags: ['CitationPreview'] },
    codeTransformers: [juliaReplTransformer()],
    config(md) {
      md.use(tabsMarkdownPlugin);
      md.use(footnote);
      mathjax.markdownConfig(md);
    },
    theme: {
      light: "github-light",
      dark: "github-dark"
    },
  },
  vite: {
    plugins: [
      mathjax.vitePlugin,
    ],
    define: {
      __DEPLOY_ABSPATH__: JSON.stringify('/'),
    },
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '../components')
      }
    },
    optimizeDeps: {
      exclude: [ 
        '@nolebase/vitepress-plugin-enhanced-readabilities/client',
        'vitepress',
        '@nolebase/ui',
      ], 
    }, 
    ssr: { 
      noExternal: [ 
        // If there are other packages that need to be processed by Vite, you can add them here.
        '@nolebase/vitepress-plugin-enhanced-readabilities',
        '@nolebase/ui',
      ], 
    },
  },
  themeConfig: {
    outline: 'deep',
    
    search: {
      provider: 'local',
      options: {
        detailedView: true
      }
    },
    nav,
    sidebar: [{ text: 'Home', link: '/index' },
{ text: 'Getting Started', link: '/getting_started' },
{ text: 'Mathematical Formulation', link: '/mathematical_formulation' },
{ text: 'Interactive Tutorials & Demos', collapsed: false, items: [
{text: 'Velocity Space Gyration', link: '/demos/velocity_rotation'},
{text: 'Circularly Polarized Alfvén Wave', link: '/demos/alfven_wave'},
{text: '1D Hybrid Shock Tube', link: '/demos/shock_tube'},
{text: '2D Lunar Wake & Waves', link: '/demos/flow_past_obstacle_2d'},
{text: '2D Planetary Magnetosphere', link: '/demos/magnetosphere_2d'},
{text: 'GEM Magnetic Reconnection', link: '/demos/gem_reconnection'},
{text: 'Kinetic Landau Damping', link: '/demos/landau_damping'},
{text: 'Two-Stream Instability', link: '/demos/two_stream'}
] },
{ text: 'CFL Alleviation & Steppers', link: '/cfl_alleviation' },
{ text: 'Spatial AMR & Scaling', link: '/spatial_amr_scaling' },
{ text: '3D Space Physics & Obstacles', link: '/space_physics_obstacles' },
{ text: 'Visualization & I/O', link: '/visualization' },
{ text: 'Physical Validations', link: '/physical_validations' },
{ text: 'Computational Performance', link: '/performance' },
{ text: 'API Reference', link: '/api' }]
,
    sidebarDrawer: false,
    editLink: { pattern: "https://https://github.com/henry2004y/VlasovDG.jl/edit/main/docs/src/:path" },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/henry2004y/VlasovDG.jl' }
    ],
    footer: {
      message: 'Made with <a href="https://luxdl.github.io/DocumenterVitepress.jl/dev/" target="_blank"><strong>DocumenterVitepress.jl</strong></a><br>',
      copyright: `© Copyright ${new Date().getUTCFullYear()}.`
    }
  }
})

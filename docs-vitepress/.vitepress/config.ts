import { existsSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, HeadConfig } from 'vitepress'
import {
  discoverReleaseVersions,
  stableCounterpart,
  stableRewrite,
  writeRedirectStub,
  writeStableStubs,
} from './stable-routes.mjs'

const GITHUB_PAGES_BASE = '/'
const SITE = 'https://sklearngeneticopt.rodrigo-arenas.com'
const PACKAGE_NAME = 'sklearn-genetic-opt'
const REPOSITORY = 'https://github.com/rodrigo-arenas/Sklearn-genetic-opt'
const PYPI = 'https://pypi.org/project/sklearn-genetic-opt/'
const GA_TAG = process.env.GOOGLE_ANALYTICS_TAG
const DOCS_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..')

const releaseVersions = discoverReleaseVersions(DOCS_ROOT)
const stableVersion = releaseVersions[0]

// Pages of the former Sphinx site and their stable counterparts (a trailing / is a section index).
const SPHINX_PAGES: Record<string, string> = {
  'index': '',
  'genindex': '',
  'py-modindex': '',
  'search': '',
  'release_notes': 'release-notes',
  'external_references': 'community/articles',
  ...Object.fromEntries(
    ['algorithms', 'callbacks', 'gafeatureselectioncv', 'gasearchcv', 'mlflow', 'plots', 'schedules', 'space']
      .map((page) => [`api/${page}`, `api/${page}`]),
  ),
  '_modules/sklearn_genetic/callbacks/base': 'api/callbacks',
  '_modules/sklearn_genetic/callbacks/early_stoppers': 'api/callbacks',
  '_modules/sklearn_genetic/callbacks/loggers': 'api/callbacks',
  '_modules/sklearn_genetic/mlflow': 'api/mlflow',
  '_modules/sklearn_genetic/mlflow_log': 'api/mlflow',
  ...Object.fromEntries(
    ['adapters', 'basic_usage', 'callbacks', 'custom_callback', 'mlflow', 'reproducibility', 'understand_cv']
      .map((page) => [`tutorials/${page}`, `guide/${page.replace(/_/g, '-')}`]),
  ),
  'notebooks/Boston_Houses_decision_tree': 'examples/pipeline-regression',
  'notebooks/Digits_decision_tree': 'examples/',
  'notebooks/Iris_feature_selection': 'examples/feature-selection',
  'notebooks/Iris_multimetric': 'examples/multi-metric',
  'notebooks/MLflow_logger': 'examples/mlflow-tracking',
  'notebooks/Pipeline_prediction': 'examples/pipeline-regression',
  'notebooks/sklearn_comparison': 'examples/sklearn-comparison',
}

// Index this standalone tutorial while it is new. After it is released, use
// the stable URL in search results and on the homepage.
const budgetedTutorial = 'versions/latest/tutorials/budgeted-optimizer-search'
const budgetedTutorialUrl =
  stableCounterpart(DOCS_ROOT, stableVersion, `${budgetedTutorial}.md`) ?? `/${budgetedTutorial}`

const versionNavItems = [
  ...releaseVersions.map((version, index) => ({
    text: index === 0 ? `${version} (stable)` : version,
    link: index === 0 ? '/stable/' : `/versions/${version}/`,
  })),
  { text: 'latest (dev)', link: '/versions/latest/' },
]

const starIcon = {
  svg: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="m12 2.6 2.9 5.9 6.5.9-4.7 4.6 1.1 6.5L12 17.4l-5.8 3.1 1.1-6.5-4.7-4.6 6.5-.9L12 2.6Z"/></svg>',
}

const forkIcon = {
  svg: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M7 3a3 3 0 0 0-1 5.83V15a4 4 0 0 0 4 4h4a3 3 0 1 0 0-2h-4a2 2 0 0 1-2-2V8.83A3 3 0 0 0 7 3Zm0 2a1 1 0 1 1 0 2 1 1 0 0 1 0-2Zm10 12a1 1 0 1 1 0 2 1 1 0 0 1 0-2Zm0-14a3 3 0 0 0-1 5.83V11a2 2 0 0 1-2 2h-2v2h2a4 4 0 0 0 4-4V8.83A3 3 0 0 0 17 3Zm0 2a1 1 0 1 1 0 2 1 1 0 0 1 0-2Z"/></svg>',
}

const issuesIcon = {
  svg: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 2a10 10 0 1 0 .01 0H12Zm0 2a8 8 0 1 1-.01 0H12Zm-1 3h2v7h-2V7Zm0 9h2v2h-2v-2Z"/></svg>',
}

const discussionsIcon = {
  svg: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M4 4h16a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H9.8L5 21v-4H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Zm0 2v9h3v1.7L9.1 15H20V6H4Zm3 3h10v2H7V9Zm0 3h7v2H7v-2Z"/></svg>',
}

const packageIcon = {
  svg: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="m12 2 9 5v10l-9 5-9-5V7l9-5Zm0 2.3L6.1 7.6 12 10.9l5.9-3.3L12 4.3ZM5 9.3v6.5l6 3.3v-6.5L5 9.3Zm14 0-6 3.3v6.5l6-3.3V9.3Z"/></svg>',
}

const versionSidebarEntries = Object.fromEntries([
  ...releaseVersions.map((version, index) => {
    const prefix = index === 0 ? '/stable' : `/versions/${version}`
    return [`${prefix}/`, versionSidebar(prefix)]
  }),
  ['/versions/latest/', versionSidebar('/versions/latest')],
])

const gaHead: HeadConfig[] = GA_TAG
  ? [
      ['script', { async: '', src: `https://www.googletagmanager.com/gtag/js?id=${GA_TAG}` }],
      ['script', {}, `window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments);}gtag('js',new Date());gtag('config','${GA_TAG}');`],
    ]
  : []

// Source directory under versions/ of a sidebar prefix; /stable renders the stable release.
function versionName(versionPrefix: string) {
  const name = versionPrefix.replace(/\/$/, '').split('/').at(-1) || versionPrefix
  return name === 'stable' ? stableVersion : name
}

function hasVersionPage(versionPrefix: string, relativePath: string) {
  const version = versionName(versionPrefix)
  const cleanPath = relativePath.replace(/^\/+/, '').replace(/\/$/, '/index')
  return existsSync(join(DOCS_ROOT, 'versions', version, `${cleanPath}.md`))
}

function pageItem(versionPrefix: string, text: string, relativePath: string) {
  return hasVersionPage(versionPrefix, relativePath)
    ? [{ text, link: `${versionPrefix}/${relativePath}` }]
    : []
}

function pageSection(
  versionPrefix: string,
  text: string,
  relativeRoot: string,
  items: Array<{ text: string; relativePath: string }>,
  collapsed = false,
) {
  const existingItems = items.flatMap((item) =>
    pageItem(versionPrefix, item.text, item.relativePath),
  )
  return hasVersionPage(versionPrefix, relativeRoot) || existingItems.length
    ? [{ text, collapsed, items: existingItems }]
    : []
}

// Sidebar shared across versions. Sections are included only when that version
// actually has the referenced pages, so frozen versions stay self-contained.
function versionSidebar(versionPrefix: string) {
  return [
    {
      text: 'Getting Started',
      collapsed: false,
      items: [
        { text: 'Introduction', link: `${versionPrefix}/` },
        ...pageItem(versionPrefix, 'How Hyperparameter Optimization Works', 'guide/how-hyperparameter-optimization-works'),
        { text: 'When to Use Genetic Algorithm Search', link: `${versionPrefix}/guide/when-to-use` },
        { text: 'Getting Started with GASearchCV', link: `${versionPrefix}/guide/basic-usage` },
        { text: 'Installation', link: `${versionPrefix}/guide/installation` },
      ],
    },
    {
      text: 'User Guide',
      collapsed: false,
      items: [
        ...pageItem(versionPrefix, 'Choosing the Right Search Space', 'guide/choosing-search-spaces'),
        ...pageItem(versionPrefix, 'Common Hyperparameter Tuning Mistakes', 'guide/common-mistakes'),
        ...pageItem(versionPrefix, 'Feature Selection Methods Compared', 'guide/feature-selection-guide'),
        { text: 'Cross-Validation in Hyperparameter Search', link: `${versionPrefix}/guide/understand-cv` },
        { text: 'Tuning scikit-learn Pipelines', link: `${versionPrefix}/guide/pipeline-tuning` },
        { text: 'Multi-Metric Optimization', link: `${versionPrefix}/guide/multi-metric` },
        { text: 'Early Stopping with Callbacks', link: `${versionPrefix}/guide/callbacks` },
        { text: 'Writing Custom Callbacks', link: `${versionPrefix}/guide/custom-callback` },
        { text: 'Adaptive Crossover & Mutation Schedules', link: `${versionPrefix}/guide/adapters` },
        { text: 'Advanced Optimizer Control', link: `${versionPrefix}/guide/advanced-optimizer-control` },
        { text: 'MLflow Integration', link: `${versionPrefix}/guide/mlflow` },
        { text: 'Tuning Outlier Detection Models', link: `${versionPrefix}/guide/outliers` },
        { text: 'Reproducibility & Checkpointing', link: `${versionPrefix}/guide/reproducibility` },
        { text: 'Troubleshooting', link: `${versionPrefix}/guide/troubleshooting` },
        { text: 'Migrating from 0.12', link: `${versionPrefix}/guide/migrating-from-0.12` },
      ],
    },
    {
      text: 'Tutorials',
      collapsed: false,
      items: [
        { text: 'Overview',                                       link: `${versionPrefix}/tutorials/` },
        ...pageItem(versionPrefix, 'Switch Optimization Backends', 'tutorials/optimizer-backends'),
        ...pageItem(versionPrefix, 'Budget and Resume a Search', 'tutorials/budgeted-optimizer-search'),
        ...pageItem(versionPrefix, 'Random Forest Hyperparameter Tuning', 'tutorials/tune-random-forest'),
        ...pageItem(versionPrefix, 'Gradient Boosting Hyperparameter Tuning', 'tutorials/tune-gradient-boosting'),
        ...pageItem(versionPrefix, 'Logistic Regression Hyperparameter Tuning', 'tutorials/tune-logistic-regression'),
        ...pageItem(versionPrefix, 'SVM Hyperparameter Tuning (C, kernel, gamma)', 'tutorials/tune-svm'),
        { text: 'XGBoost Hyperparameter Tuning',                  link: `${versionPrefix}/tutorials/tune-xgboost` },
        { text: 'LightGBM Hyperparameter Tuning',                 link: `${versionPrefix}/tutorials/tune-lightgbm` },
        { text: 'CatBoost Hyperparameter Tuning',                 link: `${versionPrefix}/tutorials/tune-catboost` },
        { text: 'Feature Selection with Genetic Algorithms',       link: `${versionPrefix}/tutorials/feature-selection` },
        { text: 'Hyperparameter Tuning for Imbalanced Datasets',  link: `${versionPrefix}/tutorials/imbalanced-classification` },
        { text: 'Isolation Forest Hyperparameter Tuning',         link: `${versionPrefix}/tutorials/isolation-forest` },
      ],
    },
    ...pageSection(versionPrefix, 'Recipes', 'recipes/', [
      { text: 'Overview', relativePath: 'recipes/' },
      { text: 'Classification', relativePath: 'recipes/classification/' },
      { text: 'Regression', relativePath: 'recipes/regression/' },
      { text: 'Feature Selection', relativePath: 'recipes/feature-selection/' },
      { text: 'Pipelines', relativePath: 'recipes/pipelines/' },
      { text: 'Scoring Metrics', relativePath: 'recipes/metrics/' },
      { text: 'Integrations', relativePath: 'recipes/integrations/' },
      { text: 'Advanced', relativePath: 'recipes/advanced/' },
    ]),
    {
      text: 'Examples',
      collapsed: false,
      items: [
        { text: 'Overview',                               link: `${versionPrefix}/examples/` },
        { text: 'Grid Search vs Genetic Algorithms',      link: `${versionPrefix}/examples/sklearn-comparison` },
        { text: 'Random Forest: All Advanced Features',   link: `${versionPrefix}/examples/advanced-rf` },
        { text: 'Pipeline Regression',                    link: `${versionPrefix}/examples/pipeline-regression` },
        { text: 'Feature Selection',                      link: `${versionPrefix}/examples/feature-selection` },
        { text: 'Multi-Metric Search',                    link: `${versionPrefix}/examples/multi-metric` },
        { text: 'MLflow Experiment Tracking',             link: `${versionPrefix}/examples/mlflow-tracking` },
        { text: 'Checkpointing & Resume',                 link: `${versionPrefix}/examples/checkpointing` },
        { text: 'Plotting Gallery',                       link: `${versionPrefix}/examples/plotting-gallery` },
      ],
    },
    {
      text: 'API Reference',
      collapsed: false,
      items: [
        { text: 'GASearchCV', link: `${versionPrefix}/api/gasearchcv` },
        { text: 'GAFeatureSelectionCV', link: `${versionPrefix}/api/gafeatureselectioncv` },
        { text: 'Config Objects', link: `${versionPrefix}/api/config` },
        { text: 'Callbacks', link: `${versionPrefix}/api/callbacks` },
        { text: 'Schedules', link: `${versionPrefix}/api/schedules` },
        { text: 'Plots', link: `${versionPrefix}/api/plots` },
        { text: 'MLflow', link: `${versionPrefix}/api/mlflow` },
        { text: 'Search Space', link: `${versionPrefix}/api/space` },
        ...pageItem(versionPrefix, 'Estimator Presets', 'api/presets'),
        ...pageItem(versionPrefix, 'Optimizer Backends', 'api/optimizer-backends'),
        { text: 'Algorithms', link: `${versionPrefix}/api/algorithms` },
      ],
    },
    ...pageSection(versionPrefix, 'Benchmarks', 'benchmarks/', [
      { text: 'Optimizer Backend Comparison', relativePath: 'benchmarks/optimizer-catalog' },
      { text: 'Bayesmark Comparison', relativePath: 'benchmarks/' },
    ]),
    ...pageSection(versionPrefix, 'Comparisons', 'comparisons/', [
      { text: 'Overview', relativePath: 'comparisons/' },
      {
        text: 'Grid vs Random vs Bayesian vs Genetic',
        relativePath: 'comparisons/grid-search-vs-genetic-algorithms',
      },
      {
        text: 'Optuna vs sklearn-genetic-opt',
        relativePath: 'comparisons/optuna-vs-sklearn-genetic-opt',
      },
    ]),
    ...pageSection(versionPrefix, 'Community', 'community/articles', [
      { text: 'Articles', relativePath: 'community/articles' },
    ]),
    {
      text: 'Release Notes',
      collapsed: false,
      items: [
        ...pageItem(versionPrefix, 'Changelog', 'release-notes'),
      ],
    },
  ]
}

// Short labels for frozen headings that cannot fit alongside a release number.
const archiveTitles: Record<string, string> = {
  'comparisons/grid-search-vs-genetic-algorithms.md': 'Grid vs Random vs Bayesian vs Genetic Search',
  'comparisons/optuna-vs-sklearn-genetic-opt.md': 'Optuna vs sklearn-genetic-opt',
  'examples/advanced-rf.md': 'Random Forest Tuning: Warm Starts and Diversity',
  'examples/sklearn-comparison.md': 'Grid vs Random vs Genetic Search Benchmark',
  'guide/adapters.md': 'Adaptive Mutation and Crossover Schedules',
  'guide/advanced-optimizer-control.md': 'Diversity, Fitness Sharing and Local Search',
  'guide/basic-usage.md': 'Getting Started with GASearchCV and GAFeatureSelectionCV',
  'guide/feature-selection-guide.md': 'Wrapper, Filter and Embedded Feature Selection',
  'guide/outliers.md': 'Tuning IsolationForest and LocalOutlierFactor',
  'guide/pipeline-tuning.md': 'Tune a scikit-learn Pipeline with Genetic Algorithms',
  'guide/reproducibility.md': 'Reproducibility and Checkpointing in Hyperparameter Tuning',
  'recipes/feature-selection/custom-scorer.md': 'Feature Selection with a Feature Count Penalty',
  'recipes/pipelines/preprocessing-pipeline.md': 'Tune Preprocessing and an Estimator in One Pipeline',
  'tutorials/imbalanced-classification.md': 'Tune Classifiers on Imbalanced Data with ROC-AUC',
  'tutorials/index.md': 'Hyperparameter Tuning Tutorials',
  'tutorials/tune-logistic-regression.md': 'Tune Logistic Regression with Genetic Algorithms',
  'tutorials/tune-svm.md': 'Tune SVM Hyperparameters: C, Kernel and Gamma',
}

export default defineConfig({
  title: PACKAGE_NAME,
  description: 'Evolutionary hyperparameter tuning and feature selection for scikit-learn',
  base: GITHUB_PAGES_BASE,
  cleanUrls: true,

  titleTemplate: ':title | sklearn-genetic-opt',

  // The stable release renders at /stable/; see stable-routes.mjs.
  rewrites: stableRewrite(stableVersion),

  sitemap: {
    hostname: SITE,
    // Released pages are advertised only at /stable/; numbered URLs consolidate there.
    transformItems: (items) => items.filter((item) => {
      const path = new URL(item.url, SITE).pathname
      return !path.startsWith('/versions/') || path === budgetedTutorialUrl
    }),
  },

  srcExclude: ['**/CLAUDE.md', '**/README.md'],

  buildEnd({ outDir }) {
    // Directory indexes also work on case-insensitive filesystems where
    // GASearchCV.html would overwrite the canonical gasearchcv.html.
    const latest = join(outDir, 'versions', 'latest')
    for (const [oldPath, destination] of [
      ['api/GASearchCV', 'api/gasearchcv'],
      ['tutorials/callbacks', 'guide/callbacks'],
    ]) {
      const target = `/versions/latest/${destination}`
      if (!existsSync(join(latest, `${destination}.html`))) {
        throw new Error(`Missing legacy URL destination: ${target}`)
      }
      writeRedirectStub(join(latest, oldPath, 'index.html'), SITE, target)
    }
    writeStableStubs(outDir, SITE, stableVersion)
    // The former Sphinx site served /en/<version>/<page>.html on this domain;
    // articles and answers still link there.
    for (const [oldPage, destination] of Object.entries(SPHINX_PAGES)) {
      const target = `/stable/${destination}`
      const built = !destination || destination.endsWith('/') ? `${destination}index.html` : `${destination}.html`
      if (!existsSync(join(outDir, 'stable', built))) {
        throw new Error(`Missing legacy URL destination: ${target}`)
      }
      for (const version of ['stable', 'latest']) {
        writeRedirectStub(join(outDir, 'en', version, `${oldPage}.html`), SITE, target)
      }
    }
  },

  transformPageData(pageData) {
    const base = SITE
    const ogImage = `${base}/brand/social-preview-1280x640.png`
    // filePath is the source path, so the /stable/ landing keeps its release number.
    const release = pageData.filePath.match(/^versions\/(\d+\.\d+)\/index\.md$/)?.[1]
    if (release) {
      pageData.title = `sklearn-genetic-opt ${release} Documentation`
      pageData.description = `Released documentation for sklearn-genetic-opt ${release}. Find examples and API references for hyperparameter tuning and feature selection with scikit-learn.`
      pageData.titleTemplate = false
    }
    const versioned = pageData.relativePath.match(/^versions\/(latest|\d+\.\d+)\/(.+)$/)
    if (versioned && versioned[2] !== 'index.md') {
      const [, version, path] = versioned
      const label = version === 'latest' ? 'dev' : `v${version}`
      const suffix = ` | ${label}`
      const title = pageData.title.length + suffix.length < 70
        ? pageData.title
        : archiveTitles[path] ?? pageData.title
      const branded = `${title} | ${PACKAGE_NAME} ${label}`
      pageData.title = branded.length < 70 ? branded : title + suffix
      pageData.description = `${label === 'dev' ? 'Development' : label}: ${pageData.description}`
      pageData.titleTemplate = false
    }
    if (`${pageData.title} | ${PACKAGE_NAME}`.length >= 70) {
      pageData.titleTemplate = false
    }
    const pageTitle = pageData.titleTemplate === false
      ? pageData.title
      : pageData.title
      ? `${pageData.title} | sklearn-genetic-opt`
      : 'sklearn-genetic-opt'
    const pageDescription =
      pageData.description ||
      'Evolutionary hyperparameter tuning and feature selection for scikit-learn'
    const cleanPath = pageData.relativePath
      .replace(/\\/g, '/')
      .replace(/index\.md$/, '')
      .replace(/\.md$/, '')
    // Copies of a stable page canonicalize to /stable/<page>; others are self-canonical.
    const counterpart = stableCounterpart(DOCS_ROOT, stableVersion, pageData.relativePath)
    const pageUrl = `${base}${counterpart ?? `/${cleanPath}`}`

    pageData.frontmatter.head ??= []
    if (pageData.relativePath.startsWith('versions/latest/') && !counterpart &&
        cleanPath !== budgetedTutorial) {
      pageData.frontmatter.head.push(['meta', { name: 'robots', content: 'noindex,follow' }])
    } else if (pageData.relativePath !== '404.md') {
      pageData.frontmatter.head.push(['meta', { name: 'robots', content: 'max-image-preview:large' }])
    }
    pageData.frontmatter.head.push(
      ['link', { rel: 'canonical',           href: pageUrl }],
      ['meta', { property: 'og:type',        content: 'website' }],
      ['meta', { property: 'og:site_name',   content: PACKAGE_NAME }],
      ['meta', { property: 'og:title',       content: pageTitle }],
      ['meta', { property: 'og:description', content: pageDescription }],
      ['meta', { property: 'og:url',         content: pageUrl }],
      ['meta', { property: 'og:image',       content: ogImage }],
      ['meta', { property: 'og:image:alt', content: 'sklearn-genetic-opt' }],
      ['meta', { name: 'twitter:card',        content: 'summary_large_image' }],
      ['meta', { name: 'twitter:title',       content: pageTitle }],
      ['meta', { name: 'twitter:description', content: pageDescription }],
      ['meta', { name: 'twitter:image',       content: ogImage }],
      ['meta', { name: 'twitter:image:alt',   content: 'sklearn-genetic-opt' }],
    )

    if (pageData.relativePath === 'index.md') {
      const budgetFeature = pageData.frontmatter.features?.find(
        (feature: { link?: string }) => feature.link === `/${budgetedTutorial}`,
      )
      if (budgetFeature) budgetFeature.link = budgetedTutorialUrl
      const packageId = `${pageUrl}#software`
      pageData.frontmatter.head.push([
        'script',
        { type: 'application/ld+json' },
        JSON.stringify({
          '@context': 'https://schema.org',
          '@graph': [
            {
              '@type': 'WebSite',
              '@id': `${pageUrl}#website`,
              name: PACKAGE_NAME,
              url: pageUrl,
              about: { '@id': packageId },
            },
            {
              '@type': 'SoftwareApplication',
              '@id': packageId,
              name: PACKAGE_NAME,
              description: pageDescription,
              applicationCategory: 'DeveloperApplication',
              operatingSystem: 'Linux, macOS, Windows',
              runtimePlatform: 'Python',
              url: pageUrl,
              sameAs: [PYPI, REPOSITORY],
              installUrl: PYPI,
              license: 'https://opensource.org/licenses/MIT',
              author: { '@type': 'Person', name: 'Rodrigo Arenas Gómez' },
              offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
            },
          ],
        }),
      ])
    }
  },

  head: [
    ['link', { rel: 'icon', type: 'image/png', sizes: '32x32', href: `${GITHUB_PAGES_BASE}brand/favicon-32.png` }],
    ['link', { rel: 'icon', type: 'image/svg+xml', sizes: 'any', href: `${GITHUB_PAGES_BASE}brand/icon.svg` }],
    ['link', { rel: 'apple-touch-icon', sizes: '180x180', href: `${GITHUB_PAGES_BASE}brand/apple-touch-icon-180.png` }],
    ...gaHead,
  ],

  themeConfig: {
    logo: { src: '/brand/logo-nav.svg', alt: 'sklearn-genetic-opt' },
    siteTitle: false,

    nav: [
      { text: 'Home', link: '/' },
      {
        text: 'Version',
        items: versionNavItems,
      },
      {
        text: 'Links',
        items: [
          { text: 'GitHub', link: REPOSITORY },
          { text: 'PyPI', link: PYPI },
        ],
      },
    ],

    sidebar: versionSidebarEntries,

    socialLinks: [
      {
        icon: 'github',
        link: 'https://github.com/rodrigo-arenas/Sklearn-genetic-opt',
        ariaLabel: 'GitHub repository',
      },
      {
        icon: starIcon,
        link: 'https://github.com/rodrigo-arenas/Sklearn-genetic-opt',
        ariaLabel: 'Star on GitHub',
      },
      {
        icon: forkIcon,
        link: 'https://github.com/rodrigo-arenas/Sklearn-genetic-opt/fork',
        ariaLabel: 'Fork on GitHub',
      },
      {
        icon: issuesIcon,
        link: 'https://github.com/rodrigo-arenas/Sklearn-genetic-opt/issues',
        ariaLabel: 'GitHub issues',
      },
      {
        icon: discussionsIcon,
        link: 'https://github.com/rodrigo-arenas/Sklearn-genetic-opt/discussions',
        ariaLabel: 'GitHub discussions',
      },
      {
        icon: packageIcon,
        link: PYPI,
        ariaLabel: 'PyPI package',
      },
    ],

    footer: {
      message: 'Released under the MIT License.',
      copyright:
        'Copyright © 2021–present <a href="https://www.rodrigo-arenas.com/">Rodrigo Arenas</a> Gómez · ' +
        '<a href="https://www.rodrigo-arenas.com/en/projects/sklearn-genetic-opt/">About this project</a>',
    },

    search: {
      provider: 'local',
    },

    editLink: {
      pattern: 'https://github.com/rodrigo-arenas/Sklearn-genetic-opt/edit/master/docs-vitepress/:path',
      text: 'Edit this page on GitHub',
    },
  },
})

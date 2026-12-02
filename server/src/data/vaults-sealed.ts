import type { MissionId, ProofLineageNode } from '../../../shared/types.js';
import { WAVE3_ARXIV_VAULTS } from './vaults-wave3.js';

export interface SealedMissionVault {
  missionId: MissionId;
  arxivId: string;
  paperTitle: string;
  authors: string;
  submittedDate: string;
  cutoffDate: string;
  canonicalExpression: string;
  canonicalEquationLatex: string;
  testVariables: string[];
  testPoints: Array<Record<string, number>>;
  requiredConcepts: Array<{ name: string; keywords: string[] }>;
  forbiddenAnachronisms: string[];
  cognitiveLeapSummary: string;
  whyFieldWasStuck: string;
  derivationSteps: Array<{
    step: number;
    title: string;
    latex: string;
    intuition: string;
    formalJustification: string;
  }>;
  failedContemporaryBaselines: Array<{
    name: string;
    year: number;
    approach: string;
    failureMode: string;
    quantitativeWall: string;
    rejectedExpression: string;
  }>;
  lineageGraph: ProofLineageNode[];
  impactMetrics: {
    keyGain: string;
    complexityShift: string;
    downstreamWave: string;
  };
  ablationBenchmarks: Array<{
    variant: string;
    metricName: string;
    value: number;
    unit: string;
    notes: string;
    passesTarget: boolean;
  }>;
  naiveHypothesis: {
    expression: string;
    rationale: string;
    failureWitness: string;
  };
  canonicalProofText: string;
}

export const SEALED_VAULTS: Record<string, SealedMissionVault> = {
  'vae-1312': {
    missionId: 'vae-1312',
    arxivId: '1312.6114',
    paperTitle: 'Auto-Encoding Variational Bayes',
    authors: 'Diederik P. Kingma, Max Welling',
    submittedDate: '2013-12-20',
    cutoffDate: '2013-12-19',
    canonicalExpression: '0.5 * (mu^2 + sigma^2 - 1 - log(sigma^2))',
    canonicalEquationLatex:
      'D_{\\mathrm{KL}}(\\mathcal{N}(\\mu,\\sigma^2) \\parallel \\mathcal{N}(0,1)) = \\frac{1}{2}\\bigl(\\mu^2 + \\sigma^2 - 1 - \\log\\sigma^2\\bigr)',
    testVariables: ['mu', 'sigma'],
    testPoints: [
      { mu: 0, sigma: 1 },
      { mu: 1.5, sigma: 0.5 },
      { mu: -2.0, sigma: 1.8 },
      { mu: 0.7, sigma: 2.5 },
    ],
    requiredConcepts: [
      { name: 'Reparameterization Trick', keywords: ['reparam', 'mu + sigma', 'eps', 'auxiliary', 'pathwise'] },
      { name: 'Variational Lower Bound (ELBO)', keywords: ['elbo', 'lower bound', 'variational', 'kl', 'divergence'] },
      { name: 'Gaussian Analytic Integration', keywords: ['gaussian', 'normal', 'variance', 'log(sigma', 'mu^2'] },
    ],
    forbiddenAnachronisms: [
      'vae', 'kingma', 'welling', 'vq-vae', 'normalizing flow', 'ddpm', 'diffusion model', 'gan', 'goodfellow',
    ],
    cognitiveLeapSummary:
      'Externalize stochasticity into parameter-free noise eps ~ N(0,1) via z = mu + sigma * eps so gradients flow directly through continuous latent samples with orders-of-magnitude lower variance than REINFORCE, while integrating the Gaussian KL penalty analytically.',
    whyFieldWasStuck:
      'Before Dec 2013, non-conjugate variational inference relied on the score-function estimator E_q[f(z) grad log q(z)], whose variance explodes with latent dimensionality, or expensive per-sample MCMC chains.',
    derivationSteps: [
      {
        step: 1,
        title: 'Decompose Marginal Log-Likelihood via Jensen Inequality',
        latex: '\\log p_\\theta(x) \\ge \\mathbb{E}_{q_\\phi(z|x)}[\\log p_\\theta(x|z)] - D_{\\mathrm{KL}}(q_\\phi(z|x) \\parallel p(z))',
        intuition: 'Introduce an amortized neural encoder q_phi(z|x) to approximate the intractable posterior p(z|x).',
        formalJustification: 'Subtracting non-negative D_KL(q_phi(z|x) || p(z|x)) yields the exact Evidence Lower Bound (ELBO).',
      },
      {
        step: 2,
        title: 'Reparameterize Continuous Latent Sampling',
        latex: 'z = g_\\phi(\\epsilon, x) = \\mu_\\phi(x) + \\sigma_\\phi(x) \\odot \\epsilon, \\qquad \\epsilon \\sim \\mathcal{N}(0, I)',
        intuition: 'Move randomness outside the computation graph of phi so backprop treats z as a deterministic differentiable transform.',
        formalJustification: 'By Law of the Unconscious Statistician, grad_phi E_q[f(z)] = E_{p(eps)}[grad_phi f(g_phi(eps, x))], slashing gradient variance.',
      },
      {
        step: 3,
        title: 'Integrate the Gaussian KL Divergence Analytically',
        latex: 'D_{\\mathrm{KL}}(\\mathcal{N}(\\mu,\\sigma^2)\\parallel\\mathcal{N}(0,1)) = \\frac{1}{2}\\bigl(\\mu^2 + \\sigma^2 - 1 - \\log\\sigma^2\\bigr)',
        intuition: 'Eliminate Monte Carlo noise on the prior regularizer entirely using E_q[z^2] = mu^2 + sigma^2.',
        formalJustification: 'Expanding E_q[-0.5 log(2pi sigma^2) - (z-mu)^2/(2sigma^2) + 0.5 log(2pi) + z^2/2] simplifies identically to 0.5*(mu^2 + sigma^2 - 1 - log(sigma^2)).',
      },
    ],
    failedContemporaryBaselines: [
      {
        name: 'Score-Function / REINFORCE VI (Paisley 2012)',
        year: 2012,
        approach: 'Differentiate through log q_phi(z|x) with Monte Carlo samples.',
        failureMode: 'Gradient variance scales catastrophically with latent dimension d_z, stalling deep neural encoders.',
        quantitativeWall: 'Grad SNR < 0.04 at d_z = 64 vs 4.8 with reparameterization',
        rejectedExpression: 'mu^2 + sigma^2',
      },
      {
        name: 'Naive L2 Autoencoder Regularizer',
        year: 2013,
        approach: 'Penalize only mu^2 + sigma^2 without the entropy term -log(sigma^2).',
        failureMode: 'Collapses posterior variance sigma -> 0, destroying generative sampling continuity.',
        quantitativeWall: 'Posterior entropy diverges to -inf as sigma -> 0',
        rejectedExpression: '0.5 * (mu^2 + sigma^2)',
      },
    ],
    lineageGraph: [
      {
        id: 'n1',
        label: 'Stochastic VI (Hoffman et al.)',
        arxivRef: '1301.3666',
        year: 2013,
        kind: 'prior-paper',
        dependsOn: [],
        detail: 'Minibatch ELBO optimization for conjugate exponential families.',
        ablationImpact: 'Without minibatch ELBO amortization, every datapoint needs separate local variational parameters.',
        matchKeywords: ['elbo', 'variational', 'hoffman', '1301.3666'],
      },
      {
        id: 'n2',
        label: 'Score-Function Variance Wall',
        arxivRef: '1206.7051',
        year: 2012,
        kind: 'bottleneck',
        dependsOn: ['n1'],
        detail: 'REINFORCE gradients exhibit prohibitive variance on deep continuous latents.',
        ablationImpact: 'Ignoring the variance wall causes noisy SGD updates that fail to train encoders.',
        matchKeywords: ['reinforce', 'variance', 'score', '1206.7051'],
      },
      {
        id: 'n3',
        label: 'Pathwise Reparameterization z = mu + sigma*eps',
        year: 2013,
        kind: 'insight',
        dependsOn: ['n2'],
        detail: 'Decouple stochastic noise eps from encoder parameters (mu, sigma).',
        ablationImpact: 'Removing reparameterization increases gradient variance by ~100x.',
        matchKeywords: ['reparam', 'mu + sigma', 'eps', 'auxiliary'],
      },
      {
        id: 'n4',
        label: 'Analytic Gaussian KL + Amortized SGVB',
        arxivRef: '1312.6114',
        year: 2013,
        kind: 'breakthrough',
        dependsOn: ['n3'],
        detail: 'Closed-form KL = 0.5*(mu^2 + sigma^2 - 1 - log(sigma^2)) with single-sample pathwise SGD.',
        ablationImpact: 'Dropping -log(sigma^2) causes sigma -> 0 collapse.',
        matchKeywords: ['0.5', 'log(sigma', 'mu^2', 'kl'],
      },
    ],
    impactMetrics: {
      keyGain: '100x lower gradient variance; single Monte Carlo sample (L=1) suffices per minibatch',
      complexityShift: 'Per-datapoint iterative inference -> O(1) amortized forward encoder pass',
      downstreamWave: 'Launched modern continuous latent generative modeling, beta-VAE, and Latent Diffusion autoencoders',
    },
    ablationBenchmarks: [
      { variant: 'REINFORCE Score-Function (L=1)', metricName: 'Grad Variance', value: 148.2, unit: 'var', notes: 'Diverges on MNIST 20D latent', passesTarget: false },
      { variant: 'L2 Penalty Only (no -log sigma^2)', metricName: 'Active Latent Units', value: 0, unit: '/20', notes: 'Posterior collapses to sigma=0', passesTarget: false },
      { variant: 'Reparameterized Analytic KL (L=1)', metricName: 'Test NLL', value: 89.4, unit: 'nats', notes: 'Smooth continuous manifold, stable SGD', passesTarget: true },
    ],
    naiveHypothesis: {
      expression: '0.5 * (mu^2 + sigma^2)',
      rationale: 'Penalize latent mean and variance quadratically toward zero without the differential entropy term.',
      failureWitness: 'At (mu=0, sigma=0.01), naive penalty gives 0.00005 while true D_KL = 4.105 nats -> drives sigma -> 0 collapse!',
    },
    canonicalProofText:
      'To optimize the variational lower bound (ELBO) E_{q(z|x)}[log p(x|z)] - D_KL(q(z|x)||p(z)) without high-variance REINFORCE score-function estimators, we apply the reparameterization trick: express continuous latent draws as a deterministic differentiable transform z = mu + sigma * eps with auxiliary noise eps ~ N(0,1). This yields low-variance pathwise backpropagation through the encoder. For Gaussian q(z|x)=N(mu, sigma^2) and unit normal prior p(z)=N(0,1), integrating E_q[log q - log p] using E_q[z^2] = mu^2 + sigma^2 gives the exact closed-form divergence 0.5 * (mu^2 + sigma^2 - 1 - log(sigma^2)), preserving entropy via -log(sigma^2) and preventing variance collapse.',
  },

  'gan-1406': {
    missionId: 'gan-1406',
    arxivId: '1406.2661',
    paperTitle: 'Generative Adversarial Nets',
    authors: 'Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, Yoshua Bengio',
    submittedDate: '2014-06-10',
    cutoffDate: '2014-06-09',
    canonicalExpression: 'p_data / (p_data + p_g)',
    canonicalEquationLatex: 'D^*_G(x) = \\frac{p_{\\mathrm{data}}(x)}{p_{\\mathrm{data}}(x) + p_g(x)}',
    testVariables: ['p_data', 'p_g'],
    testPoints: [
      { p_data: 0.5, p_g: 0.5 },
      { p_data: 0.8, p_g: 0.2 },
      { p_data: 0.15, p_g: 0.9 },
      { p_data: 2.3, p_g: 1.1 },
    ],
    requiredConcepts: [
      { name: 'Minimax Adversarial Game', keywords: ['minimax', 'adversarial', 'generator', 'discriminator', 'two-player', 'classifier'] },
      { name: 'Optimal Density-Ratio Classifier', keywords: ['p_data / (p_data + p_g)', 'density ratio', 'derivative', 'optimum'] },
      { name: 'Jensen-Shannon Equilibrium', keywords: ['jensen-shannon', 'jsd', 'log(4)', 'ln 4', 'equilibrium', '1/2'] },
    ],
    forbiddenAnachronisms: [
      'gan', 'goodfellow', 'wgan', 'wasserstein', 'stylegan', 'dcgan', 'ddpm', 'diffusion',
    ],
    cognitiveLeapSummary:
      'Replace intractable explicit likelihoods and fixed-noise NCE with a dynamic two-player minimax game where an adaptive classifier D estimates the exact density ratio p_data/(p_data+p_g), turning generator minimization into exact Jensen-Shannon divergence minimization.',
    whyFieldWasStuck:
      'Explicit density models struggled with intractable partition functions (Boltzmann machines) or pixel-averaged blur (Gaussian VAEs), while NCE used static noise distributions easily separated in high dimensions.',
    derivationSteps: [
      {
        step: 1,
        title: 'Define the Two-Player Value Functional',
        latex: 'V(D, G) = \\int_x \\bigl[ p_{\\mathrm{data}}(x)\\log D(x) + p_g(x)\\log(1 - D(x)) \\bigr] dx',
        intuition: 'Train D to assign probability 1 to real data and 0 to generated samples G(z), while G tries to maximize D(G(z)).',
        formalJustification: 'Change of variables z -> x = G(z) expresses the second expectation directly as an integral over implicit density p_g(x).',
      },
      {
        step: 2,
        title: 'Solve Pointwise Calculus Optimum for Fixed G',
        latex: '\\frac{\\partial}{\\partial y}\\bigl[a\\log y + b\\log(1-y)\\bigr] = \\frac{a}{y} - \\frac{b}{1-y} = 0 \\implies D^*_G(x) = \\frac{p_{\\mathrm{data}}(x)}{p_{\\mathrm{data}}(x) + p_g(x)}',
        intuition: 'At any point x, the optimal classifier equals the exact Bayesian posterior probability that x came from the real distribution.',
        formalJustification: 'Second derivative -a/y^2 - b/(1-y)^2 < 0 confirms a unique strict global maximum on (0,1).',
      },
      {
        step: 3,
        title: 'Reduce Virtual Training Criterion to Jensen-Shannon Divergence',
        latex: 'C(G) = V(D^*_G, G) = -\\log 4 + 2\\cdot \\mathrm{JSD}(p_{\\mathrm{data}} \\parallel p_g) \\ge -\\log 4',
        intuition: 'Since JSD >= 0 with equality iff p_g = p_data, the unique global minimax saddle recovers the true data distribution.',
        formalJustification: 'Multiplying inside each log by 2/2 isolates -log 4 plus KL(p_data || M) + KL(p_g || M) where M = (p_data + p_g)/2.',
      },
    ],
    failedContemporaryBaselines: [
      {
        name: 'Fixed-Noise Contrastive Estimation (Gutmann 2010)',
        year: 2010,
        approach: 'Classify data against a fixed Gaussian noise model p_n.',
        failureMode: 'Classifier saturates instantly in high-dimensional image space, yielding zero informative gradients.',
        quantitativeWall: 'Accuracy hits 99.99% in 1 epoch -> vanishing gradient',
        rejectedExpression: 'p_data / p_g',
      },
      {
        name: 'Unnormalized Density Ratio Classifier',
        year: 2014,
        approach: 'Use unbounded ratio p_data / p_g directly as probability output.',
        failureMode: 'Violates probability bounds (0,1) whenever p_data > p_g, making log(1 - D) undefined.',
        quantitativeWall: 'log(1 - D) becomes NaN for p_data > p_g',
        rejectedExpression: 'p_data / (2 * p_g)',
      },
    ],
    lineageGraph: [
      {
        id: 'n1',
        label: 'Noise-Contrastive Estimation',
        arxivRef: '1006.1011',
        year: 2010,
        kind: 'prior-paper',
        dependsOn: [],
        detail: 'Logistic classifier estimates density ratio against fixed noise.',
        ablationImpact: 'Without density-ratio classification, explicit partition functions return.',
        matchKeywords: ['nce', 'gutmann', '1006.1011', 'density ratio'],
      },
      {
        id: 'n2',
        label: 'Adaptive Adversarial Generator Game',
        year: 2014,
        kind: 'insight',
        dependsOn: ['n1'],
        detail: 'Replace static noise p_n with a neural generator p_g updated adversarially.',
        ablationImpact: 'Static noise makes classification trivial in high dimensions.',
        matchKeywords: ['adversarial', 'minimax', 'generator', 'two-player'],
      },
      {
        id: 'n3',
        label: 'Bayes-Optimal Discriminator D* = p_data/(p_data+p_g)',
        arxivRef: '1406.2661',
        year: 2014,
        kind: 'breakthrough',
        dependsOn: ['n2'],
        detail: 'Proves minimax saddle achieves -ln 4 + 2*JSD(p_data || p_g) with unique optimum p_g = p_data.',
        ablationImpact: 'Without exact D*, the link to JSD global convergence breaks.',
        matchKeywords: ['p_data / (p_data + p_g)', 'jsd', 'jensen-shannon', 'log 4'],
      },
    ],
    impactMetrics: {
      keyGain: 'Sharp single-pass implicit sampling with zero Markov chains or explicit likelihoods',
      complexityShift: 'Iterative MCMC inference -> O(1) feedforward neural sample generation',
      downstreamWave: 'Catalyzed a decade of adversarial generative modeling, image synthesis, and distribution matching',
    },
    ablationBenchmarks: [
      { variant: 'Fixed-Noise NCE Classifier', metricName: 'Gradient Signal', value: 0.001, unit: 'norm', notes: 'Saturates immediately on images', passesTarget: false },
      { variant: 'Unbounded Ratio D = p_data/p_g', metricName: 'Valid Loss Domain', value: 0, unit: '%', notes: 'NaN whenever p_data > p_g', passesTarget: false },
      { variant: 'Minimax D* = p_data/(p_data+p_g)', metricName: 'Equilibrium Value', value: -1.386, unit: '-ln 4', notes: 'Recovers p_g = p_data at D*=0.5', passesTarget: true },
    ],
    naiveHypothesis: {
      expression: 'p_data / p_g',
      rationale: 'Output the raw likelihood ratio p_data / p_g as the classifier score.',
      failureWitness: 'At p_data=0.8, p_g=0.2, raw ratio = 4.0 > 1 -> violates D in (0,1) and causes log(1 - D) = NaN!',
    },
    canonicalProofText:
      'Formulate implicit density estimation as a two-player minimax game V(D,G) = E_{p_data}[log D(x)] + E_{p_g}[log(1 - D(x))]. Fixing the generator G, the pointwise integrand a*log(y) + b*log(1-y) is strictly concave on (0,1) and attains its unique maximum at dy = 0 -> a/y = b/(1-y), yielding the optimal classifier D*(x) = p_data / (p_data + p_g). Substituting D*(x) back into V(D*, G) yields -log(4) + 2 * JSD(p_data || p_g), proving the unique global equilibrium occurs when p_g = p_data and D*(x) = 1/2.',
  },

  'resnet-1512': {
    missionId: 'resnet-1512',
    arxivId: '1512.03385',
    paperTitle: 'Deep Residual Learning for Image Recognition',
    authors: 'Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun',
    submittedDate: '2015-12-10',
    cutoffDate: '2015-12-09',
    canonicalExpression: '1 + dF',
    canonicalEquationLatex: 'y = x + \\mathcal{F}(x, \\{W_i\\}), \\qquad \\frac{\\partial y}{\\partial x} = 1 + \\frac{\\partial \\mathcal{F}}{\\partial x}',
    testVariables: ['dF'],
    testPoints: [
      { dF: 0 },
      { dF: 0.15 },
      { dF: -0.25 },
      { dF: 0.8 },
    ],
    requiredConcepts: [
      { name: 'Residual Reformulation F(x) = H(x) - x', keywords: ['residual', 'h(x) - x', 'x + f', 'shortcut', 'skip', 'identity'] },
      { name: 'Degradation vs Overfitting Diagnosis', keywords: ['degradation', 'training error', 'identity mapping', 'plain', '56'] },
      { name: 'Unimpeded Additive Gradient Highway', keywords: ['1 + df', 'gradient', 'jacobian', 'chain rule', 'vanish'] },
    ],
    forbiddenAnachronisms: [
      'resnet', 'kaiming he', 'densenet', 'transformer', 'vit', 'vision transformer',
    ],
    cognitiveLeapSummary:
      'Instead of forcing stacked nonlinear conv layers to approximate the identity H(x)=x directly, add a parameter-free identity shortcut y = x + F(x) so layers only learn perturbations around identity and backprop gains an additive "1" gradient highway across 152+ layers.',
    whyFieldWasStuck:
      'Even after Batch Normalization (Feb 2015), 56-layer plain ConvNets had higher training error than 20-layer nets; Highway Networks (May 2015) used learned gates T(x) that added parameters and could still close the carry path.',
    derivationSteps: [
      {
        step: 1,
        title: 'Diagnose the Deep Degradation Paradox',
        latex: '\\text{Err}_{\\mathrm{train}}(\\text{56-layer plain}) > \\text{Err}_{\\mathrm{train}}(\\text{20-layer plain})',
        intuition: 'By construction, a deeper network with identity extra layers cannot have higher training error — so SGD optimization itself is failing to learn identity mappings.',
        formalJustification: 'Driving multiple nonlinear ReLU+Conv layers to approximate H(x)=x is poorly conditioned compared to driving weights toward zero.',
      },
      {
        step: 2,
        title: 'Reparameterize Target Mapping as Residual Perturbation',
        latex: '\\mathcal{H}(x) = \\mathcal{F}(x, \\{W_i\\}) + x',
        intuition: 'If identity is optimal, the solver trivially pushes W_i -> 0 so F(x) -> 0.',
        formalJustification: 'Parameter-free identity skip connection adds zero parameters and zero extra FLOPs while keeping the shortcut permanently open.',
      },
      {
        step: 3,
        title: 'Derive the Additive Gradient Highway',
        latex: '\\frac{\\partial x_{l+1}}{\\partial x_l} = 1 + \\frac{\\partial \\mathcal{F}(x_l)}{\\partial x_l} \\implies \\frac{\\partial \\mathcal{L}}{\\partial x_l} = \\frac{\\partial \\mathcal{L}}{\\partial x_L}\\!\\left(1 + \\frac{\\partial}{\\partial x_l}\\sum_{i=l}^{L-1}\\mathcal{F}(x_i)\\right)',
        intuition: 'Even when residual Jacobians dF are small, the constant additive term "1" propagates gradients directly across hundreds of layers.',
        formalJustification: 'Unlike plain multiplicative products prod(dH_i) which decay exponentially as 0.8^100 ~ 2e-10, additive identity preserves O(1) gradient norm.',
      },
    ],
    failedContemporaryBaselines: [
      {
        name: 'Plain 56-Layer ConvNet + BatchNorm',
        year: 2015,
        approach: 'Stack 56 3x3 convolutions with BatchNorm without skip connections.',
        failureMode: 'Multiplicative Jacobian product dF^56 decays exponentially, causing severe training degradation.',
        quantitativeWall: 'CIFAR-10 error 8.75% (56-layer) vs 7.5% (20-layer)',
        rejectedExpression: 'dF',
      },
      {
        name: 'Gated Highway Network (Srivastava May 2015)',
        year: 2015,
        approach: 'Data-dependent sigmoid carry gate y = H*T + x*(1-T).',
        failureMode: 'Extra gating weights double parameters and allow T(x)->1 to shut down gradient highways.',
        quantitativeWall: 'Degrades above 100 layers on ImageNet',
        rejectedExpression: '0.5 * dF',
      },
    ],
    lineageGraph: [
      {
        id: 'n1',
        label: 'VGG Deep 3x3 ConvNets',
        arxivRef: '1409.1556',
        year: 2014,
        kind: 'prior-paper',
        dependsOn: [],
        detail: 'Showed depth drives representation power up to 19 layers.',
        ablationImpact: 'Without depth motivation, shallow networks plateau.',
        matchKeywords: ['vgg', '1409.1556', 'depth'],
      },
      {
        id: 'n2',
        label: 'Batch Normalization',
        arxivRef: '1502.03167',
        year: 2015,
        kind: 'prior-paper',
        dependsOn: ['n1'],
        detail: 'Ruled out simple activation explosion/vanishing, isolating the degradation puzzle.',
        ablationImpact: 'Without BatchNorm, degradation is confounded with covariate shift.',
        matchKeywords: ['batch norm', '1502.03167', 'degradation'],
      },
      {
        id: 'n3',
        label: 'Parameter-Free Identity Shortcut y = x + F(x)',
        arxivRef: '1512.03385',
        year: 2015,
        kind: 'breakthrough',
        dependsOn: ['n2'],
        detail: 'Unconditional identity skip yields Jacobian 1 + dF and enables 152-layer ImageNet convergence (3.57% top-5 error).',
        ablationImpact: 'Removing the additive 1 restores exponential gradient decay at L=100.',
        matchKeywords: ['1 + df', 'identity', 'shortcut', 'residual'],
      },
    ],
    impactMetrics: {
      keyGain: '3.57% ImageNet top-5 error (surpassing human baseline) with 152 layers',
      complexityShift: 'Multiplicative gradient decay O(rho^L) -> Additive O(1) gradient highway',
      downstreamWave: 'Residual connections became the universal backbone of every modern deep network and Transformer',
    },
    ablationBenchmarks: [
      { variant: 'Plain 56-Layer + BatchNorm', metricName: 'Depth-56 Grad Norm', value: 0.0004, unit: 'L2', notes: 'Degradation: worse train error than 20-layer', passesTarget: false },
      { variant: 'Highway Gated Shortcut (T=0.8)', metricName: 'Depth-100 Grad Norm', value: 0.031, unit: 'L2', notes: 'Gate closes carry path', passesTarget: false },
      { variant: 'Identity Shortcut y = x + F(x)', metricName: 'Depth-152 Grad Norm', value: 1.04, unit: 'L2', notes: 'O(1) gradient highway, 3.57% top-5', passesTarget: true },
    ],
    naiveHypothesis: {
      expression: 'dF',
      rationale: 'Stack plain nonlinear layers y = F(x) relying solely on BatchNorm for gradient stability.',
      failureWitness: 'For |dF| = 0.8 across L=56 layers, multiplicative gradient 0.8^56 = 3.7e-6 vanishes; additive (1 + dF) preserves >= 1.0!',
    },
    canonicalProofText:
      'Plain ultra-deep ConvNets suffer the degradation problem where 56-layer networks exhibit higher training error than 20-layer networks because stacked nonlinear layers struggle to approximate the identity mapping. By reparameterizing each block as an additive residual perturbation y = x + F(x, {W_i}) with a parameter-free identity shortcut, approximating identity simply drives weights toward zero. Differentiating via the chain rule gives the exact local Jacobian dy/dx = 1 + dF, creating an unimpeded additive gradient highway across arbitrary depth L.',
  },

  'attention-1706': {
    missionId: 'attention-1706',
    arxivId: '1706.03762',
    paperTitle: 'Attention Is All You Need',
    authors: 'Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin',
    submittedDate: '2017-06-12',
    cutoffDate: '2017-06-11',
    canonicalExpression: '(q * k) / sqrt(d)',
    canonicalEquationLatex:
      '\\mathrm{Attention}(Q, K, V) = \\mathrm{softmax}\\!\\left(\\frac{Q K^\\top}{\\sqrt{d_k}}\\right) V',
    testVariables: ['q', 'k', 'd'],
    testPoints: [
      { q: 2, k: 3, d: 64 },
      { q: -1.5, k: 4, d: 16 },
      { q: 3.2, k: 2.5, d: 512 },
      { q: 1, k: 1, d: 4 },
    ],
    requiredConcepts: [
      { name: 'Variance Scaling of Dot Products', keywords: ['variance', 'sqrt(d', 'd_k', 'std', 'unit variance'] },
      { name: 'Softmax Saturation Prevention', keywords: ['softmax', 'saturat', 'vanish', 'gradient', 'logit'] },
      { name: 'Recurrence-Free Parallel O(1) Path', keywords: ['parallel', 'recurrence', 'o(1)', 'self-attention', 'position'] },
    ],
    forbiddenAnachronisms: [
      'transformer', 'vaswani', 'bert', 'gpt', 'flashattention', 'rope', 'llama', 'chatgpt',
    ],
    cognitiveLeapSummary:
      'Dispense with recurrence and convolutions entirely: pure parallel multi-head self-attention achieves O(1) path length between any two tokens, stabilized at large head dimension d by dividing dot-product logits by sqrt(d) to prevent softmax gradient saturation.',
    whyFieldWasStuck:
      'Seq2seq RNNs/LSTMs were sequentially bound in O(N) steps, ConvS2S still needed stacked layers for long-range dependencies, and unscaled dot-product attention (Luong 2015) mysteriously lost to slower additive attention at large hidden dimensions d.',
    derivationSteps: [
      {
        step: 1,
        title: 'Eliminate Sequential Recurrence with Pairwise Self-Attention',
        latex: '\\text{Path Length: } O(N)_{\\text{RNN}} \\to O(\\log_k N)_{\\text{Conv}} \\to O(1)_{\\text{Self-Attn}}',
        intuition: 'Every token attends directly to every other token in a single parallel BLAS GEMM operation.',
        formalJustification: 'Removes sequential data dependency across sequence positions, unlocking full GPU tensor parallelism.',
      },
      {
        step: 2,
        title: 'Analyze Dot-Product Variance Explosion',
        latex: 'q_i, k_i \\stackrel{\\text{i.i.d.}}{\\sim} \\mathcal{N}(0,1) \\implies \\mathbb{E}[q\\cdot k] = 0, \\quad \\mathrm{Var}(q\\cdot k) = \\sum_{i=1}^{d} \\mathrm{Var}(q_i k_i) = d',
        intuition: 'At d=512, dot-product logits have standard deviation ~22.6, pushing softmax outputs to {0, 1} one-hot corners.',
        formalJustification: 'Softmax Jacobian diag(p) - p p^T vanishes exponentially when max logit margin >> 1.',
      },
      {
        step: 3,
        title: 'Restore Unit Logit Variance via 1/sqrt(d) Scaling',
        latex: '\\mathrm{Var}\\!\\left(\\frac{q\\cdot k}{\\sqrt{d}}\\right) = \\frac{1}{d}\\mathrm{Var}(q\\cdot k) = 1',
        intuition: 'Dividing logits by sqrt(d) keeps softmax squarely in its high-gradient regime regardless of head dimension d.',
        formalJustification: 'Allows fast matrix-multiply dot-product attention to match/beat additive attention while running at peak GEMM utilization.',
      },
    ],
    failedContemporaryBaselines: [
      {
        name: 'Unscaled Dot-Product Attention (Luong 2015)',
        year: 2015,
        approach: 'Compute softmax(Q K^T) V directly without variance normalization.',
        failureMode: 'At d >= 64, dot-product magnitude grows as sqrt(d), saturating softmax and stalling backprop.',
        quantitativeWall: 'Softmax entropy drops to 0.02 nats at d=512; BLEU drops -4.2',
        rejectedExpression: 'q * k',
      },
      {
        name: 'Over-Scaled 1/d Attention',
        year: 2017,
        approach: 'Divide logits by d instead of sqrt(d).',
        failureMode: 'Variance shrinks as 1/d -> 0, collapsing attention weights to a flat uniform average 1/N.',
        quantitativeWall: 'Attention weights lose selectivity as d grows',
        rejectedExpression: '(q * k) / d',
      },
    ],
    lineageGraph: [
      {
        id: 'n1',
        label: 'Bahdanau Additive Attention',
        arxivRef: '1409.0473',
        year: 2014,
        kind: 'prior-paper',
        dependsOn: [],
        detail: 'Showed alignment attention relieves seq2seq bottleneck.',
        ablationImpact: 'Without content-based alignment, fixed-width RNN context vectors fail on long sentences.',
        matchKeywords: ['bahdanau', '1409.0473', 'additive'],
      },
      {
        id: 'n2',
        label: 'Luong Dot-Product Saturation Anomaly',
        arxivRef: '1508.04025',
        year: 2015,
        kind: 'bottleneck',
        dependsOn: ['n1'],
        detail: 'Dot-product attention is GEMM-fast but degrades at high dimension d.',
        ablationImpact: 'Unexplained degradation forced models back to slow additive MLPs.',
        matchKeywords: ['luong', '1508.04025', 'saturat', 'dot'],
      },
      {
        id: 'n3',
        label: 'Scaled Dot-Product (q*k)/sqrt(d) + Pure Self-Attention',
        arxivRef: '1706.03762',
        year: 2017,
        kind: 'breakthrough',
        dependsOn: ['n2'],
        detail: 'Restores unit logit variance and removes RNNs completely for 28.4 WMT14 EN-DE BLEU in 3.5 days.',
        ablationImpact: 'Dropping 1/sqrt(d) saturates softmax; keeping RNNs destroys O(1) parallel training.',
        matchKeywords: ['sqrt(d', 'variance', 'parallel', 'o(1)'],
      },
    ],
    impactMetrics: {
      keyGain: '28.4 WMT14 EN-DE BLEU at 1/10th the training FLOPs of prior seq2seq ensembles',
      complexityShift: 'O(N) sequential steps -> O(1) parallel depth with O(1) max token path length',
      downstreamWave: 'Became the foundational architecture of all modern LLMs, multimodal models, and scientific foundation models',
    },
    ablationBenchmarks: [
      { variant: 'Unscaled Dot-Product (q*k) at d=512', metricName: 'Softmax Grad Norm', value: 0.0002, unit: 'L2', notes: 'Severe softmax saturation', passesTarget: false },
      { variant: 'Over-Scaled (q*k)/d at d=512', metricName: 'Attention Sharpness', value: 0.012, unit: 'KL', notes: 'Collapses to uniform 1/N mean', passesTarget: false },
      { variant: 'Scaled (q*k)/sqrt(d) + Multi-Head', metricName: 'WMT14 EN-DE BLEU', value: 28.4, unit: 'BLEU', notes: 'Unit variance, full GEMM parallelism', passesTarget: true },
    ],
    naiveHypothesis: {
      expression: 'q * k',
      rationale: 'Use raw multiplicative dot products directly inside softmax for maximum speed.',
      failureWitness: 'At d=512 with unit-variance entries, Var(q*k) = 512 (std = 22.63) -> softmax saturates to 1-hot with gradient < 1e-6!',
    },
    canonicalProofText:
      'Replacing sequential RNN recurrence with parallel pairwise self-attention reduces maximum token-to-token path length to O(1) and enables full parallel GEMM training (paired with positional encodings). However, when query and key components are independent with mean 0 and variance 1, the raw dot product has variance d, pushing logits into extreme regions where softmax gradients vanish. Dividing the logit by sqrt(d) gives (q * k) / sqrt(d), restoring exact unit variance Var = 1 across all head dimensions d and preventing softmax saturation.',
  },

  'ddpm-2006': {
    missionId: 'ddpm-2006',
    arxivId: '2006.11239',
    paperTitle: 'Denoising Diffusion Probabilistic Models',
    authors: 'Jonathan Ho, Ajay Jain, Pieter Abbeel',
    submittedDate: '2020-06-19',
    cutoffDate: '2020-06-18',
    canonicalExpression: 'sqrt(alpha_bar) * x0 + sqrt(1 - alpha_bar) * eps',
    canonicalEquationLatex: 'x_t = \\sqrt{\\bar{\\alpha}_t}\\, x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\, \\epsilon, \\qquad \\epsilon \\sim \\mathcal{N}(0, \\mathbf{I})',
    testVariables: ['alpha_bar', 'x0', 'eps'],
    testPoints: [
      { alpha_bar: 0.64, x0: 1.5, eps: -0.5 },
      { alpha_bar: 0.25, x0: -2.0, eps: 1.2 },
      { alpha_bar: 0.9, x0: 0.8, eps: 0.3 },
      { alpha_bar: 0.04, x0: 3.0, eps: -1.1 },
    ],
    requiredConcepts: [
      { name: 'Closed-Form Variance-Preserving Marginal', keywords: ['sqrt(alpha_bar)', 'sqrt(1 - alpha_bar)', 'closed-form', 'variance'] },
      { name: 'Gaussian Additivity Induction', keywords: ['gaussian', 'independent', 'product', 'alpha_bar', 'beta'] },
      { name: 'Noise Prediction Objective', keywords: ['eps', 'noise', 'mse', 'score', 'simple'] },
    ],
    forbiddenAnachronisms: [
      'ddpm', 'ho et al', 'ddim', 'stable diffusion', 'latent diffusion', 'classifier-free guidance', 'flow matching',
    ],
    cognitiveLeapSummary:
      'Collapse T=1000 sequential Gaussian noising transitions into a single closed-form variance-preserving jump x_t = sqrt(alpha_bar)*x0 + sqrt(1-alpha_bar)*eps, then reparameterize reverse denoising to predict the injected noise eps with a simple unweighted MSE loss.',
    whyFieldWasStuck:
      'Sohl-Dickstein (2015) diffusion models suffered noisy variational bounds and low image fidelity, while Song & Ermon (2019) score matching had not yet unified with discrete-time variational diffusion.',
    derivationSteps: [
      {
        step: 1,
        title: 'Define Variance-Preserving Markov Noising Kernel',
        latex: 'q(x_t \\mid x_{t-1}) = \\mathcal{N}\\!\\bigl(\\sqrt{\\alpha_t}\\, x_{t-1},\\; (1-\\alpha_t)\\mathbf{I}\\bigr), \\quad \\alpha_t = 1 - \\beta_t',
        intuition: 'At every step, scale signal by sqrt(alpha_t) and add variance (1-alpha_t) so total variance stays bounded.',
        formalJustification: 'If Var(x_{t-1}) = 1, then Var(x_t) = alpha_t * 1 + (1 - alpha_t) = 1.',
      },
      {
        step: 2,
        title: 'Merge Independent Gaussians by Induction',
        latex: 'x_t = \\sqrt{\\bar{\\alpha}_t}\\, x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\, \\epsilon, \\qquad \\bar{\\alpha}_t = \\prod_{s=1}^t \\alpha_s',
        intuition: 'Jump directly from clean image x_0 to any arbitrary timestep t in O(1) without simulating steps 1..t-1.',
        formalJustification: 'Merging N(0, alpha_t(1-alpha_{t-1})) and N(0, 1-alpha_t) gives variance alpha_t - alpha_t alpha_{t-1} + 1 - alpha_t = 1 - alpha_t alpha_{t-1}.',
      },
      {
        step: 3,
        title: 'Simplify Reverse ELBO to Noise-Prediction MSE',
        latex: '\\mathcal{L}_{\\mathrm{simple}}(\\theta) = \\mathbb{E}_{t, x_0, \\epsilon}\\!\\Bigl[\\|\\epsilon - \\epsilon_\\theta(\\sqrt{\\bar{\\alpha}_t} x_0 + \\sqrt{1-\\bar{\\alpha}_t}\\epsilon, t)\\|^2\\Bigr]',
        intuition: 'Predicting noise eps instead of mean mu_t aligns diffusion with multi-scale denoising score matching.',
        formalJustification: 'Dropping the step-dependent weighting factor down-weights trivial low-noise steps and prioritizes perceptual structure.',
      },
    ],
    failedContemporaryBaselines: [
      {
        name: 'Linear Interpolation x_t = alpha_bar*x0 + (1-alpha_bar)*eps',
        year: 2019,
        approach: 'Blend signal and noise linearly without square roots.',
        failureMode: 'Total variance drops to alpha_bar^2 + (1-alpha_bar)^2 = 0.5 at midpoint, breaking variance preservation.',
        quantitativeWall: 'Midpoint variance shrinks 50%, misaligning SNR schedule',
        rejectedExpression: 'alpha_bar * x0 + (1 - alpha_bar) * eps',
      },
      {
        name: 'Sequential 1000-Step Unrolled ELBO Mean Prediction',
        year: 2015,
        approach: 'Predict reverse posterior mean mu_theta directly with full ELBO weights.',
        failureMode: 'Over-weights high-frequency pixel noise at tiny t, causing poor CIFAR-10 FID (>25).',
        quantitativeWall: 'CIFAR-10 FID 25.3 vs 3.17 with eps-prediction',
        rejectedExpression: 'x0 + (1 - alpha_bar) * eps',
      },
    ],
    lineageGraph: [
      {
        id: 'n1',
        label: 'Nonequilibrium Thermodynamics Diffusion',
        arxivRef: '1503.03585',
        year: 2015,
        kind: 'prior-paper',
        dependsOn: [],
        detail: 'Proposed gradual Gaussian forward/reverse Markov chains.',
        ablationImpact: 'Foundation of the variational forward-reverse diffusion bound.',
        matchKeywords: ['sohl-dickstein', '1503.03585', 'markov'],
      },
      {
        id: 'n2',
        label: 'Noise-Conditioned Score Networks',
        arxivRef: '1907.05600',
        year: 2019,
        kind: 'prior-paper',
        dependsOn: ['n1'],
        detail: 'Showed multi-scale noise-conditioned score matching generates high-fidelity images.',
        ablationImpact: 'Provided the bridge to unweighted noise-prediction loss.',
        matchKeywords: ['song', 'ermon', '1907.05600', 'score'],
      },
      {
        id: 'n3',
        label: '1-Shot Closed-Form Marginal + Simple Noise MSE',
        arxivRef: '2006.11239',
        year: 2020,
        kind: 'breakthrough',
        dependsOn: ['n2'],
        detail: 'x_t = sqrt(alpha_bar)*x0 + sqrt(1-alpha_bar)*eps achieves CIFAR-10 FID 3.17, rivaling top GANs.',
        ablationImpact: 'Dropping square roots breaks variance preservation; predicting x0 degrades FID.',
        matchKeywords: ['sqrt(alpha_bar)', 'sqrt(1 - alpha_bar)', 'eps', 'variance'],
      },
    ],
    impactMetrics: {
      keyGain: 'CIFAR-10 FID 3.17 (matching SOTA GANs without adversarial instability)',
      complexityShift: 'O(T) sequential forward rollouts -> O(1) arbitrary-timestep training sample',
      downstreamWave: 'Powered Stable Diffusion, Imagen, DALL-E 2, Sora, and AlphaFold 3',
    },
    ablationBenchmarks: [
      { variant: 'Linear Blend alpha_bar*x0 + (1-alpha_bar)*eps', metricName: 'Midpoint Variance', value: 0.5, unit: 'var', notes: 'Violates unit-variance preservation', passesTarget: false },
      { variant: 'Direct Mean Prediction (2015 ELBO)', metricName: 'CIFAR-10 FID', value: 25.3, unit: 'FID', notes: 'Blurry global structure', passesTarget: false },
      { variant: 'Closed-Form VP Jump + eps-Prediction', metricName: 'CIFAR-10 FID', value: 3.17, unit: 'FID', notes: 'Exact variance=1, SOTA fidelity', passesTarget: true },
    ],
    naiveHypothesis: {
      expression: 'alpha_bar * x0 + (1 - alpha_bar) * eps',
      rationale: 'Convexly interpolate clean signal and Gaussian noise linearly.',
      failureWitness: 'At alpha_bar=0.5 with Var(x0)=Var(eps)=1, Var(x_t) = 0.25 + 0.25 = 0.5 != 1 (variance collapses at midpoint)!',
    },
    canonicalProofText:
      'By induction on independent Gaussian transitions q(x_t|x_{t-1}) = N(sqrt(alpha_t)*x_{t-1}, (1-alpha_t)I), summing independent Gaussians merges variances as alpha_t*(1-alpha_{t-1}) + (1-alpha_t) = 1 - alpha_t*alpha_{t-1}. Defining the cumulative retention product alpha_bar = prod(alpha_s) gives the exact closed-form 1-shot forward marginal x_t = sqrt(alpha_bar) * x0 + sqrt(1 - alpha_bar) * eps, preserving unit variance alpha_bar + (1 - alpha_bar) = 1 at every timestep t and simplifying the variational objective to unweighted noise prediction MSE.',
  },

  'lora-2106': {
    missionId: 'lora-2106',
    arxivId: '2106.09685',
    paperTitle: 'LoRA: Low-Rank Adaptation of Large Language Models',
    authors: 'Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen',
    submittedDate: '2021-06-17',
    cutoffDate: '2021-06-16',
    canonicalExpression: 'r * (d + k) / (d * k)',
    canonicalEquationLatex: '\\Delta W = B A, \\qquad \\frac{|\\Theta_{\\mathrm{LoRA}}|}{|\\Theta_{\\mathrm{full}}|} = \\frac{r(d + k)}{d k}',
    testVariables: ['r', 'd', 'k'],
    testPoints: [
      { r: 8, d: 1024, k: 1024 },
      { r: 4, d: 4096, k: 4096 },
      { r: 16, d: 2048, k: 8192 },
      { r: 2, d: 512, k: 256 },
    ],
    requiredConcepts: [
      { name: 'Low-Rank Factored Update Delta W = B A', keywords: ['low-rank', 'b * a', 'ba', 'rank', 'subspace', 'intrinsic'] },
      { name: 'Zero-Latency Linear Merging', keywords: ['zero', 'latency', 'merge', 'w_0 +', 'fold', 'linear'] },
      { name: 'Parameter Ratio r(d+k)/(dk)', keywords: ['r * (d + k) / (d * k)', 'd * r + r * k', 'trainable', 'vram'] },
    ],
    forbiddenAnachronisms: [
      'lora', 'qlora', 'dora', 'galore', 'edward hu', 'peft',
    ],
    cognitiveLeapSummary:
      'Freeze pretrained weight W_0 and express task adaptation as a purely linear low-rank product Delta W = (alpha/r) B A (with B initialized to 0), cutting trainable parameters by 1,000x–10,000x and folding into W_0 at inference with literally zero latency overhead.',
    whyFieldWasStuck:
      'Full fine-tuning of 175B models required 1.2TB of Adam states and 350GB checkpoints per task, sequential Adapter modules added inference latency, and Prefix-Tuning consumed sequence length.',
    derivationSteps: [
      {
        step: 1,
        title: 'Hypothesize Low Intrinsic Rank of Weight Updates',
        latex: '\\Delta W \\in \\mathbb{R}^{d \\times k}, \\quad \\mathrm{rank}(\\Delta W) \\le r \\ll \\min(d, k)',
        intuition: 'Building on Aghajanyan (2020), the weight *change* Delta W during fine-tuning lies in a tiny low-rank subspace.',
        formalJustification: 'Factoring Delta W = B A with B in R^{d x r} and A in R^{r x k} enforces exact rank <= r.',
      },
      {
        step: 2,
        title: 'Zero-Init & Zero-Latency Inference Merge',
        latex: 'h = W_0 x + \\frac{\\alpha}{r} B A x = \\Bigl(W_0 + \\frac{\\alpha}{r} B A\\Bigr) x',
        intuition: 'Initialize A ~ N(0, sigma^2) and B = 0 so Delta W = 0 at step 0; at deployment add (alpha/r)BA straight into W_0.',
        formalJustification: 'Because no nonlinearity sits between A and B, distributivity collapses adaptation into the exact same single GEMM as base inference.',
      },
      {
        step: 3,
        title: 'Derive Exact Trainable Parameter Compression Ratio',
        latex: '\\frac{\\mathrm{params}(B) + \\mathrm{params}(A)}{\\mathrm{params}(W_0)} = \\frac{d r + r k}{d k} = \\frac{r(d + k)}{d k}',
        intuition: 'For d=k=12288 and r=4, trainable weights drop by 1,536x while matching or exceeding full fine-tuning quality.',
        formalJustification: 'Adam optimizer states scale strictly with r(d+k) instead of d*k, slashing GPU VRAM by 3x on GPT-3 175B.',
      },
    ],
    failedContemporaryBaselines: [
      {
        name: 'Sequential Bottleneck Adapters (Houlsby 2019)',
        year: 2019,
        approach: 'Insert nonlinear MLP bottleneck layers in series with Transformer sublayers.',
        failureMode: 'Nonlinearity prevents weight merging, adding 20–30% online inference latency at small batch size.',
        quantitativeWall: '+24% p95 latency overhead at batch=1',
        rejectedExpression: 'r / (d * k)',
      },
      {
        name: 'Full-Rank Fine-Tuning',
        year: 2020,
        approach: 'Update all d*k entries of W_0 with AdamW.',
        failureMode: '350GB checkpoint per task and 1.2TB VRAM requirement for 175B models.',
        quantitativeWall: '100% trainable params; infeasible multi-tenant serving',
        rejectedExpression: '1',
      },
    ],
    lineageGraph: [
      {
        id: 'n1',
        label: 'Intrinsic Dimensionality of Fine-Tuning',
        arxivRef: '2012.13255',
        year: 2020,
        kind: 'prior-paper',
        dependsOn: [],
        detail: 'Proved adaptation trajectories live in low-dimensional subspaces.',
        ablationImpact: 'Without low intrinsic rank, rank-r updates would underfit downstream tasks.',
        matchKeywords: ['intrinsic', 'aghajanyan', '2012.13255', 'subspace'],
      },
      {
        id: 'n2',
        label: 'Adapter Inference Latency Wall',
        arxivRef: '1902.00751',
        year: 2019,
        kind: 'bottleneck',
        dependsOn: ['n1'],
        detail: 'Nonlinear bottleneck layers cannot merge into W_0.',
        ablationImpact: 'Blocks deployment in latency-sensitive production LLM serving.',
        matchKeywords: ['adapter', 'latency', '1902.00751', 'nonlin'],
      },
      {
        id: 'n3',
        label: 'Linear Factored Delta W = BA + Ratio r(d+k)/(dk)',
        arxivRef: '2106.09685',
        year: 2021,
        kind: 'breakthrough',
        dependsOn: ['n2'],
        detail: '10,000x smaller checkpoints, 3x lower VRAM, and exact zero inference latency via linear weight merging.',
        ablationImpact: 'Adding a nonlinearity between B and A destroys mergeability.',
        matchKeywords: ['r * (d + k) / (d * k)', 'merge', 'zero', 'rank'],
      },
    ],
    impactMetrics: {
      keyGain: '10,000x smaller task checkpoints (35MB vs 350GB) with 0.0ms inference latency overhead',
      complexityShift: 'O(dk) trainable params & optimizer states -> O(r(d+k)) with rank r=4..8',
      downstreamWave: 'Became the universal standard for open-source and enterprise LLM fine-tuning (including right inside this app!)',
    },
    ablationBenchmarks: [
      { variant: 'Full Fine-Tuning (175B)', metricName: 'Checkpoint Size', value: 350000, unit: 'MB', notes: '1.2 TB VRAM required', passesTarget: false },
      { variant: 'Sequential Adapters (2019)', metricName: 'Batch-1 Latency Delta', value: 24.3, unit: '%', notes: 'Cannot merge nonlinearity into W_0', passesTarget: false },
      { variant: 'Linear Rank-r Factor Delta W=BA (r=4)', metricName: 'Batch-1 Latency Delta', value: 0.0, unit: '%', notes: '35MB checkpoint, 0ms merge overhead', passesTarget: true },
    ],
    naiveHypothesis: {
      expression: 'r / (d * k)',
      rationale: 'Assume a rank-r update only costs r scalar parameters instead of both factor matrices B (d x r) and A (r x k).',
      failureWitness: 'A rank-r matrix in R^{d x k} requires d*r + r*k = r*(d+k) parameters (for d=k=1024, r=8: 16,384 params, not 8)!',
    },
    canonicalProofText:
      'Inspired by low intrinsic dimensionality of fine-tuning, we freeze base matrix W_0 (d x k) and inject a purely linear rank-r bypass Delta W = (alpha/r) * B * A where B is d x r (initialized to 0) and A is r x k. Because no nonlinearity sits between A and B, at deployment W_merged = W_0 + (alpha/r) B A folds linearly into base weights with zero inference latency. Counting trainable entries gives d*r + r*k parameters vs d*k for full fine-tuning, yielding the exact compression ratio r * (d + k) / (d * k).',
  },

  'flashattention-2205': {
    missionId: 'flashattention-2205',
    arxivId: '2205.14135',
    paperTitle: 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness',
    authors: 'Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré',
    submittedDate: '2022-05-27',
    cutoffDate: '2022-05-26',
    canonicalExpression: '(N^2 * d^2) / M',
    canonicalEquationLatex: '\\mathrm{HBM\\_IO} = \\Theta\\!\\left(\\frac{N^2 d^2}{M}\\right)',
    testVariables: ['N', 'd', 'M'],
    testPoints: [
      { N: 1024, d: 64, M: 100000 },
      { N: 4096, d: 64, M: 100000 },
      { N: 2048, d: 128, M: 200000 },
      { N: 512, d: 32, M: 50000 },
    ],
    requiredConcepts: [
      { name: 'HBM vs On-Chip SRAM Memory Hierarchy', keywords: ['hbm', 'sram', 'bandwidth', 'memory-bound', 'io-aware'] },
      { name: 'Block Tiling + Online Softmax Rescaling', keywords: ['tile', 'tiling', 'block', 'online softmax', 'running max', 'milakov'] },
      { name: 'IO Complexity N^2 d^2 / M', keywords: ['n^2 * d^2', 'm', 'recomput', 'materialize'] },
    ],
    forbiddenAnachronisms: [
      'flashattention', 'tri dao', 'ring attention', 'pagedattention', 'vllm',
    ],
    cognitiveLeapSummary:
      'Optimize for GPU HBM memory traffic rather than FLOPs: fuse QK^T, online safe softmax, and V-multiplication into a single SRAM-tiled kernel that never writes the N x N attention matrix to HBM, cutting HBM IO to Theta(N^2 d^2 / M) and delivering 2–4x faster exact attention.',
    whyFieldWasStuck:
      'Researchers spent years designing approximate linear/sparse attention (Performer, Linformer) to reduce FLOPs, yet wall-clock runtime barely improved because standard attention was bottlenecked by HBM reads/writes of the N x N intermediate tensors S and P.',
    derivationSteps: [
      {
        step: 1,
        title: 'Diagnose the Memory-Bandwidth Bottleneck',
        latex: '\\mathrm{HBM\\_IO}_{\\mathrm{std}} = \\Theta(N d + N^2), \\qquad \\mathrm{BW}_{\\mathrm{SRAM}} \\approx 19\\,\\mathrm{TB/s} \\gg \\mathrm{BW}_{\\mathrm{HBM}} \\approx 1.5\\,\\mathrm{TB/s}',
        intuition: 'Reading/writing N x N matrices S and P between HBM and SRAM dominates runtime over the actual matrix multiplications.',
        formalJustification: 'Even though FLOPs are O(N^2 d), arithmetic intensity of elementwise softmax/dropout/masking is < 1 FLOP/byte.',
      },
      {
        step: 2,
        title: 'Tile Q, K, V in SRAM with Online Softmax',
        latex: 'B_c = \\left\\lceil \\frac{M}{4 d} \\right\\rceil, \\qquad T_c = \\left\\lceil \\frac{N}{B_c} \\right\\rceil = \\Theta\\!\\left(\\frac{N d}{M}\\right)',
        intuition: 'Keep K_j, V_j blocks resident in fast SRAM of size M and update running row-max m_i and normalizer l_i on the fly.',
        formalJustification: 'Milakov & Gimelshein (2018) online softmax identity guarantees exact bit-for-bit mathematical equivalence without storing N x N.',
      },
      {
        step: 3,
        title: 'Sum Total HBM Transfers Across Outer Blocks',
        latex: '\\mathrm{HBM\\_IO} = T_c \\cdot \\Theta(N d) = \\Theta\\!\\left(\\frac{N d}{M} \\cdot N d\\right) = \\Theta\\!\\left(\\frac{N^2 d^2}{M}\\right)',
        intuition: 'When d^2 < M (e.g. d=64 -> d^2=4096 << M=100,000 on A100), HBM IO drops by up to 9x–24x over standard Theta(N^2)!',
        formalJustification: 'Storing only O(N) logsumexp scalars enables recomputing tiles in SRAM during backprop with strictly less HBM IO than saving P.',
      },
    ],
    failedContemporaryBaselines: [
      {
        name: 'Standard PyTorch Materialized Attention',
        year: 2017,
        approach: 'Write S=QK^T, P=softmax(S), and dropout mask to HBM sequentially.',
        failureMode: 'O(N^2) HBM memory footprint causes OOM at long context and wastes >75% runtime waiting on HBM bandwidth.',
        quantitativeWall: 'OOM at N=16K; Theta(N^2) HBM reads/writes',
        rejectedExpression: 'N^2 + N * d',
      },
      {
        name: 'Linear/Kernel Approximation (Performer 2020)',
        year: 2020,
        approach: 'Approximate softmax via random features for O(Nd) FLOPs.',
        failureMode: 'Degrades perplexity and loses exact softmax sharpness without beating fused kernels at N<=4096.',
        quantitativeWall: '+1.8 perplexity degradation vs exact attention',
        rejectedExpression: 'N * d',
      },
    ],
    lineageGraph: [
      {
        id: 'n1',
        label: 'Online Safe Softmax Normalizer',
        arxivRef: '1805.02867',
        year: 2018,
        kind: 'prior-paper',
        dependsOn: [],
        detail: 'Exact streaming rescaling of running max m and denominator l.',
        ablationImpact: 'Without online softmax rescaling, exact block-wise attention is impossible.',
        matchKeywords: ['online softmax', 'milakov', '1805.02867', 'running max'],
      },
      {
        id: 'n2',
        label: 'O(1)-Memory Chunked Attention (Rabe & Staats)',
        arxivRef: '2112.05682',
        year: 2021,
        kind: 'prior-paper',
        dependsOn: ['n1'],
        detail: 'Proved exact attention does not require O(N^2) working memory.',
        ablationImpact: 'Showed memory reduction, though without HBM-optimal fused tiling.',
        matchKeywords: ['rabe', '2112.05682', 'chunk', 'memory'],
      },
      {
        id: 'n3',
        label: 'IO-Aware SRAM Tiling + Recomputation: Theta(N^2 d^2 / M)',
        arxivRef: '2205.14135',
        year: 2022,
        kind: 'breakthrough',
        dependsOn: ['n2'],
        detail: 'Cuts HBM traffic by 9x and trains GPT-2 3x faster with exact attention and O(N) memory.',
        ablationImpact: 'Materializing P in HBM forfeits the entire wall-clock speedup.',
        matchKeywords: ['(n^2 * d^2) / m', 'sram', 'hbm', 'tile'],
      },
    ],
    impactMetrics: {
      keyGain: '3x wall-clock speedup & 10–20x memory reduction with 100% exact attention',
      complexityShift: 'Theta(N^2 + Nd) HBM IO -> Theta(N^2 d^2 / M) HBM IO and O(N) memory',
      downstreamWave: 'Unlocked 128K–1M+ context windows across every modern frontier LLM',
    },
    ablationBenchmarks: [
      { variant: 'Standard Materialized Attention (N=4096)', metricName: 'HBM Bytes Moved', value: 138.4, unit: 'MB', notes: 'Materializes N x N S and P in HBM', passesTarget: false },
      { variant: 'Unfused Chunked Attention', metricName: 'Wall-Clock Speedup', value: 1.05, unit: 'x', notes: 'Saves VRAM but still HBM-bound', passesTarget: false },
      { variant: 'SRAM-Tiled Online Softmax + Recompute', metricName: 'HBM Bytes Moved', value: 15.1, unit: 'MB', notes: '9.1x less HBM IO, 3.1x faster wall-clock', passesTarget: true },
    ],
    naiveHypothesis: {
      expression: 'N^2 + N * d',
      rationale: 'Assume exact attention fundamentally requires Theta(N^2) HBM transfers to store intermediate attention weights.',
      failureWitness: 'At N=4096, d=64, M=100000: standard N^2 = 16.78M HBM accesses, while tiled (N^2*d^2)/M = 687K -> 24x fewer HBM accesses!',
    },
    canonicalProofText:
      'Standard attention is memory-bandwidth bound because it writes the N x N matrices S = QK^T and P = softmax(S) to slow HBM. Using Milakov & Gimelshein online softmax rescaling inside fast on-chip SRAM of size M, we tile K and V into blocks of size B_c = ceil(M/(4d)), requiring T_c = ceil(N/B_c) = Theta(N*d/M) outer passes. Each outer pass streams Q and O (Theta(N*d) elements) once between HBM and SRAM without ever materializing N x N in HBM, yielding total HBM IO complexity (N^2 * d^2) / M (and recomputing tiles in SRAM during backprop from O(N) logsumexp stats).',
  },

  'dpo-2305': {
    missionId: 'dpo-2305',
    arxivId: '2305.18290',
    paperTitle: 'Direct Preference Optimization: Your Language Model is Secretly a Reward Model',
    authors: 'Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn',
    submittedDate: '2023-05-29',
    cutoffDate: '2023-05-28',
    canonicalExpression: '-log(1 / (1 + exp(-beta * (dw - dl))))',
    canonicalEquationLatex:
      '\\mathcal{L}_{\\mathrm{DPO}} = -\\log \\sigma\\!\\Bigl(\\beta \\log\\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\mathrm{ref}}(y_w|x)} - \\beta \\log\\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\mathrm{ref}}(y_l|x)}\\Bigr)',
    testVariables: ['beta', 'dw', 'dl'],
    testPoints: [
      { beta: 0.1, dw: 1.5, dl: -0.5 },
      { beta: 0.5, dw: 0.2, dl: 0.8 },
      { beta: 0.25, dw: 2.0, dl: 0.1 },
      { beta: 1.0, dw: -0.3, dl: -1.2 },
    ],
    requiredConcepts: [
      { name: 'Closed-Form KL-Constrained Gibbs Policy', keywords: ['gibbs', 'z(x)', 'partition', 'pi_ref', 'kl'] },
      { name: 'Exact Partition Function Cancellation', keywords: ['cancel', 'bradley-terry', 'difference', 'r*(x, y_w) - r*(x, y_l)', 'implicit reward'] },
      { name: 'Direct Binary Cross-Entropy Loss', keywords: ['sigmoid', 'beta', 'dw - dl', 'log', 'reward model'] },
    ],
    forbiddenAnachronisms: [
      'dpo', 'rafailov', 'orpo', 'simpo', 'grpo', 'deepseek-r1', 'kto',
    ],
    cognitiveLeapSummary:
      'Invert the exact closed-form Gibbs solution of KL-regularized RLHF so the reward model becomes an explicit function of the policy ratio beta*log(pi/pi_ref) + beta*log Z(x); substituting into Bradley-Terry cancels the intractable partition function Z(x) identically, collapsing PPO + RLHF into a single stable supervised cross-entropy loss.',
    whyFieldWasStuck:
      'RLHF required training a separate reward model and running high-variance online PPO with 4 concurrent models in VRAM, plagued by reward hacking and brittle KL coefficient tuning.',
    derivationSteps: [
      {
        step: 1,
        title: 'Write Exact Optimum of KL-Constrained Reward Maximization',
        latex: '\\pi_r(y|x) = \\frac{1}{Z(x)} \\pi_{\\mathrm{ref}}(y|x) \\exp\\!\\left(\\frac{1}{\\beta} r(x, y)\\right)',
        intuition: 'KL-regularized RL has a unique analytical Gibbs-Boltzmann optimal policy.',
        formalJustification: 'Rewriting the RLHF objective as -beta * D_KL(pi || pi_r) + const shows pi* = pi_r uniquely.',
      },
      {
        step: 2,
        title: 'Invert to Reparameterize Reward via Policy',
        latex: 'r(x, y) = \\beta \\log \\frac{\\pi_r(y|x)}{\\pi_{\\mathrm{ref}}(y|x)} + \\beta \\log Z(x)',
        intuition: 'Every language model policy implicitly defines a unique reward function up to prompt-dependent constant beta*log Z(x).',
        formalJustification: 'Taking logs of both sides of the Gibbs optimum isolates r(x,y) exactly.',
      },
      {
        step: 3,
        title: 'Cancel Z(x) Inside Bradley-Terry Preference Likelihood',
        latex: 'r(x, y_w) - r(x, y_l) = \\beta (d_w - d_l) \\implies \\mathcal{L}_{\\mathrm{DPO}} = -\\log \\frac{1}{1 + \\exp(-\\beta(d_w - d_l))}',
        intuition: 'Since y_w and y_l share the same prompt x, the intractable partition term beta*log Z(x) cancels identically!',
        formalJustification: 'Maximum likelihood over human preference pairs trains the policy directly with zero reward model and zero RL sampling.',
      },
    ],
    failedContemporaryBaselines: [
      {
        name: '2-Stage Reward Model + Online PPO (InstructGPT 2022)',
        year: 2022,
        approach: 'Fit separate Bradley-Terry RM, then run online PPO rollouts with critic + ref models.',
        failureMode: 'Requires 4 models in memory, high rollout variance, and reward hacking at large KL drift.',
        quantitativeWall: '4x VRAM overhead; unstable PPO divergence',
        rejectedExpression: '-(dw - dl)',
      },
      {
        name: 'Unbounded Linear Margin Loss -beta*(dw - dl)',
        year: 2023,
        approach: 'Maximize log-ratio difference linearly without the logistic sigmoid saturation.',
        failureMode: 'Unbounded negative loss drives pi(y_l) -> 0 and collapses language fluency/entropy.',
        quantitativeWall: 'Perplexity explodes to >500 after 50 steps',
        rejectedExpression: '-beta * (dw - dl)',
      },
    ],
    lineageGraph: [
      {
        id: 'n1',
        label: 'Bradley-Terry RLHF & InstructGPT',
        arxivRef: '2203.02155',
        year: 2022,
        kind: 'prior-paper',
        dependsOn: [],
        detail: 'Established KL-regularized PPO over Bradley-Terry preference models.',
        ablationImpact: 'Defines the exact alignment objective and preference data format.',
        matchKeywords: ['instructgpt', '2203.02155', 'bradley-terry', 'ppo'],
      },
      {
        id: 'n2',
        label: 'Closed-Form Gibbs Policy (AWR)',
        arxivRef: '1910.00177',
        year: 2019,
        kind: 'prior-paper',
        dependsOn: ['n1'],
        detail: 'Provides the analytical policy solution pi* propto pi_ref exp(r/beta).',
        ablationImpact: 'Without the closed-form Gibbs bijection, r cannot be inverted in terms of pi.',
        matchKeywords: ['gibbs', '1910.00177', 'z(x)', 'partition'],
      },
      {
        id: 'n3',
        label: 'Z(x) Cancellation -> Direct Logistic Loss -log sigma(beta(dw-dl))',
        arxivRef: '2305.18290',
        year: 2023,
        kind: 'breakthrough',
        dependsOn: ['n2'],
        detail: 'Eliminates reward model & online PPO completely, outperforming PPO on summarization and dialogue.',
        ablationImpact: 'Dropping sigmoid causes unbounded collapse; dropping pi_ref removes KL anchor.',
        matchKeywords: ['cancel', 'sigmoid', 'dw - dl', 'beta'],
      },
    ],
    impactMetrics: {
      keyGain: 'Matches or beats PPO RLHF with 2x less VRAM, zero RL rollouts, and a single cross-entropy loss',
      complexityShift: '4-model online RL loop -> 2-model supervised contrastive objective',
      downstreamWave: 'Became the dominant open-source alignment method (Zephyr, Llama-3, Qwen) and inspired KTO/ORPO/SimPO',
    },
    ablationBenchmarks: [
      { variant: 'Unbounded Linear Margin -beta*(dw-dl)', metricName: 'Val Perplexity', value: 612.4, unit: 'PPL', notes: 'Unbounded loss collapses generation fluency', passesTarget: false },
      { variant: 'Online PPO + Reward Model (4 models)', metricName: 'Win Rate vs SFT', value: 58.2, unit: '%', notes: 'High variance & 4x memory cost', passesTarget: false },
      { variant: 'Closed-Form Logistic -log sigma(beta*(dw-dl))', metricName: 'Win Rate vs SFT', value: 61.4, unit: '%', notes: 'Exact Z(x) cancellation, stable supervised loss', passesTarget: true },
    ],
    naiveHypothesis: {
      expression: '-beta * (dw - dl)',
      rationale: 'Maximize the log-ratio margin directly with a linear loss instead of the Bradley-Terry logistic log-sigmoid.',
      failureWitness: 'At dw=20, dl=-20, linear loss = -40*beta -> unbounded negative gradient drives policy collapse, whereas -log(sigma(z)) smoothly saturates to 0!',
    },
    canonicalProofText:
      'Starting from the KL-constrained RLHF objective max E[r(x,y)] - beta*D_KL(pi||pi_ref), the exact analytical Gibbs optimal policy satisfies pi*(y|x) = (1/Z(x)) pi_ref(y|x) exp(r(x,y)/beta). Inverting yields the implicit reward r*(x,y) = beta * log(pi*(y|x)/pi_ref(y|x)) + beta * log Z(x). Substituting r*(x, y_w) - r*(x, y_l) into the Bradley-Terry preference model cancels the intractable partition function beta*log Z(x) identically, producing the exact closed-form logistic preference loss -log(1 / (1 + exp(-beta * (dw - dl)))) with zero reward model and zero online RL.',
  },
};

export function registerDynamicVault(vault: SealedMissionVault): void {
  SEALED_VAULTS[vault.missionId] = vault;
}

Object.assign(SEALED_VAULTS, WAVE3_ARXIV_VAULTS);

import { randomBytes } from 'node:crypto';
import { parse, type MathNode } from 'mathjs';

const ALLOWED_FUNCTIONS = new Set([
  'sqrt',
  'log',
  'ln',
  'exp',
  'abs',
  'sin',
  'cos',
  'tan',
  'tanh',
  'min',
  'max',
  'pow',
  'sigmoid',
]);

const ALLOWED_OPERATORS = new Set([
  'add',
  'subtract',
  'multiply',
  'divide',
  'pow',
  'unaryMinus',
  'unaryPlus',
]);

function normalizeExpr(raw: string): string {
  return raw
    .trim()
    .replace(/\u2212/g, '-')
    .replace(/\bln\s*\(/g, 'log(')
    .replace(/\bsigma\s*\(/g, 'sigmoid(');
}

function validateAst(node: MathNode, allowedVars: Set<string>, depth = 0): void {
  if (depth > 32) throw new Error('Expression nesting depth exceeds sandbox limit.');
  if (node.type === 'ConstantNode') return;
  if (node.type === 'ParenthesisNode') {
    const pNode = node as MathNode & { content: MathNode };
    validateAst(pNode.content, allowedVars, depth + 1);
    return;
  }
  if (node.type === 'SymbolNode') {
    const sym = (node as MathNode & { name: string }).name;
    if (sym === 'pi' || sym === 'e' || allowedVars.has(sym)) return;
    throw new Error(`Disallowed symbol "${sym}". Allowed variables: ${[...allowedVars].join(', ')}`);
  }
  if (node.type === 'OperatorNode') {
    const op = node as MathNode & { fn: string; args: MathNode[] };
    if (!ALLOWED_OPERATORS.has(op.fn)) {
      throw new Error(`Disallowed operator "${op.fn}".`);
    }
    for (const arg of op.args) validateAst(arg, allowedVars, depth + 1);
    return;
  }
  if (node.type === 'FunctionNode') {
    const fn = node as MathNode & { fn: { name?: string }; args: MathNode[] };
    const fnName = fn.fn?.name ?? '';
    if (!ALLOWED_FUNCTIONS.has(fnName)) {
      throw new Error(`Disallowed function "${fnName}".`);
    }
    for (const arg of fn.args) validateAst(arg, allowedVars, depth + 1);
    return;
  }
  throw new Error(`Unsupported AST node type "${node.type}".`);
}

function evalAstNode(node: MathNode, env: Record<string, number>): number {
  if (node.type === 'ConstantNode') {
    return Number((node as MathNode & { value: unknown }).value);
  }
  if (node.type === 'ParenthesisNode') {
    return evalAstNode((node as MathNode & { content: MathNode }).content, env);
  }
  if (node.type === 'SymbolNode') {
    const name = (node as MathNode & { name: string }).name;
    if (name === 'pi') return Math.PI;
    if (name === 'e') return Math.E;
    if (name in env) return env[name];
    throw new Error(`Unbound variable "${name}"`);
  }
  if (node.type === 'OperatorNode') {
    const op = node as MathNode & { fn: string; args: MathNode[] };
    const vals = op.args.map((a) => evalAstNode(a, env));
    switch (op.fn) {
      case 'unaryMinus':
        return -vals[0];
      case 'unaryPlus':
        return +vals[0];
      case 'add':
        return vals[0] + vals[1];
      case 'subtract':
        return vals[0] - vals[1];
      case 'multiply':
        return vals[0] * vals[1];
      case 'divide':
        return vals[0] / vals[1];
      case 'pow':
        return Math.pow(vals[0], vals[1]);
      default:
        throw new Error(`Unsupported operator ${op.fn}`);
    }
  }
  if (node.type === 'FunctionNode') {
    const fn = node as MathNode & { fn: { name: string }; args: MathNode[] };
    const vals = fn.args.map((a) => evalAstNode(a, env));
    switch (fn.fn.name) {
      case 'sqrt':
        return Math.sqrt(vals[0]);
      case 'log':
      case 'ln':
        return Math.log(vals[0]);
      case 'exp':
        return Math.exp(vals[0]);
      case 'abs':
        return Math.abs(vals[0]);
      case 'sin':
        return Math.sin(vals[0]);
      case 'cos':
        return Math.cos(vals[0]);
      case 'tan':
        return Math.tan(vals[0]);
      case 'tanh':
        return Math.tanh(vals[0]);
      case 'min':
        return Math.min(...vals);
      case 'max':
        return Math.max(...vals);
      case 'pow':
        return Math.pow(vals[0], vals[1]);
      case 'sigmoid':
        return 1 / (1 + Math.exp(-vals[0]));
      default:
        throw new Error(`Unsupported function ${fn.fn.name}`);
    }
  }
  throw new Error(`Cannot evaluate node ${node.type}`);
}

export function evaluateSafeExpression(
  expression: string,
  env: Record<string, number>,
  extraAllowedVars: string[] = [],
): number {
  if (!expression || expression.length > 240) {
    throw new Error('Expression must be between 1 and 240 characters.');
  }
  const normalized = normalizeExpr(expression);
  const ast = parse(normalized);
  const allowedVars = new Set([...Object.keys(env), ...extraAllowedVars]);
  validateAst(ast, allowedVars);
  const out = evalAstNode(ast, env);
  if (!Number.isFinite(out)) {
    throw new Error(`Expression evaluated to non-finite value (${out}).`);
  }
  return out;
}

export function generateAntiCheatPoints(
  basePoints: Array<Record<string, number>>,
  count = 6,
): Array<Record<string, number>> {
  if (basePoints.length === 0) return [];
  const keys = Object.keys(basePoints[0]);
  const mins: Record<string, number> = {};
  const maxs: Record<string, number> = {};
  for (const k of keys) {
    const vals = basePoints.map((p) => p[k]);
    mins[k] = Math.min(...vals);
    maxs[k] = Math.max(...vals);
  }
  const bytes = randomBytes(Math.max(1, count * keys.length * 2));
  const extra: Array<Record<string, number>> = [];
  let bi = 0;
  for (let i = 0; i < count; i++) {
    const pt: Record<string, number> = {};
    for (const k of keys) {
      const u = ((bytes[bi % bytes.length] << 8) | bytes[(bi + 1) % bytes.length]) / 65535;
      bi += 2;
      const lo = mins[k];
      const hi = maxs[k];
      const span = Math.max(0.1, hi - lo);
      // Sample strictly inside [lo, hi] so domain invariants (e.g. alpha_bar in (0,1), sigma > 0) always hold!
      pt[k] = Number((lo + (0.05 + 0.9 * u) * span).toFixed(5));
    }
    extra.push(pt);
  }
  return [...basePoints, ...extra];
}

export function areExpressionsEquivalent(
  submittedExpr: string,
  canonicalExpr: string,
  testPoints: Array<Record<string, number>>,
  tol = 1e-5,
): { equivalent: boolean; maxError: number; detail: string } {
  const allPoints = generateAntiCheatPoints(testPoints, 6);
  let maxErr = 0;
  try {
    for (const pt of allPoints) {
      const expected = evaluateSafeExpression(canonicalExpr, pt);
      const actual = evaluateSafeExpression(submittedExpr, pt);
      const denom = Math.max(1, Math.abs(expected));
      const relErr = Math.abs(actual - expected) / denom;
      if (relErr > maxErr) maxErr = relErr;
      if (relErr > tol) {
        return {
          equivalent: false,
          maxError: relErr,
          detail: `Mismatch at ${JSON.stringify(pt)}: expected ${expected.toFixed(6)}, got ${actual.toFixed(6)}`,
        };
      }
    }
    return {
      equivalent: true,
      maxError: maxErr,
      detail: `Matched canonical formula across ${allPoints.length}/${allPoints.length} canonical + randomized test points (max rel err ${maxErr.toExponential(2)}).`,
    };
  } catch (err) {
    return {
      equivalent: false,
      maxError: Infinity,
      detail: err instanceof Error ? err.message : 'Expression parse error',
    };
  }
}

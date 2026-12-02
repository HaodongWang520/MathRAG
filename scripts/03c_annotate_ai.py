"""步骤 3c：AI 辅助标注概念抽取样本（生成 annotation_sample.csv 的 correct/missing）。

标注口径：
- correct：extracted 中确实贴合问题主题的概念。来自帖子标签的概念视为正确（原作者标注）；
  来自正文匹配的概念按"是否真正切题"判断，多义词（means/constants/relations/
  applications/products/definition/differential 等）的偶然出现判为误抽。
- missing：词表内明显适用但没抽到的概念，只补最明确的一两个。

注意：这是 AI 辅助标注，正式写进报告前应人工抽检一遍。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# qid -> (correct, missing)，概念名用 | 分隔
ANNOTATIONS: dict[str, tuple[str, str]] = {
    "q0001311": ("elementary number theory|integers|proof verification", ""),
    "q0003847": ("analysis|calculus of variations|limsup and liminf|real analysis", ""),
    "q0001565": ("derivatives|fluid dynamics|vector fields", ""),
    "q0003579": ("calculus|limits", "asymptotics"),
    "q0003427": ("calculus|maxima minima", "optimization"),
    "q0003442": ("combinatorics|extremal combinatorics|integer partitions|integers|ramsey theory", ""),
    "q0001954": ("functions|limits|real analysis", "multivariable calculus"),
    "q0002025": ("general topology|manifolds|metric spaces", "algebraic topology"),
    "q0003954": ("algebra precalculus|complex numbers|mathematica|roots", ""),
    "q0000277": ("ordinary differential equations|power series", ""),
    "q0002190": ("probability", "conditional probability"),
    "q0001937": ("cryptography|inverse", "modular arithmetic"),
    "q0003840": ("computer science|context free grammar", "formal languages"),
    "q0000081": ("abstract algebra|group theory", ""),
    "q0002804": ("complex numbers|inverse|linear algebra|matrices", "eigenvalues eigenvectors"),
    "q0001179": ("logic", "propositional calculus"),
    "q0001611": ("finite groups|group theory|simple groups", ""),
    "q0002178": ("closed form|generating functions|power series|random walk|sequences and series|summation", ""),
    "q0001101": ("linear algebra|vector spaces", ""),
    "q0001010": ("covering spaces|manifolds", "algebraic topology|homology cohomology"),
    "q0003521": ("indefinite integrals|pattern recognition|polynomials", ""),
    "q0001585": ("combinatorial game theory|graph theory|trees", ""),
    "q0001629": ("algebra precalculus|limits|logarithms|sequences and series", ""),
    "q0000163": ("calculus|limits", "radicals"),
    "q0002171": ("general topology|real analysis", ""),
    "q0000599": ("functional analysis|hilbert spaces|linear algebra|vector spaces", ""),
    "q0003800": ("integration|trigonometric integrals", "indefinite integrals"),
    "q0000508": ("ordinary differential equations", "dirac delta"),
    "q0002501": ("first order logic|integers|logic|predicate logic|quantifiers", ""),
    "q0000326": ("linear algebra|matrices|polynomials|vector spaces", "eigenvalues eigenvectors"),
    "q0003469": ("complex analysis|inverse|matrices", "spectral theory"),
    "q0001403": ("euclidean geometry|geometry|ratio|triangles", ""),
    "q0002721": ("ordinary differential equations|recurrence relations", "power series"),
    "q0002782": ("coloring|contest math|graph theory|ramsey theory", ""),
    "q0000906": ("linear algebra|vector spaces", ""),
    "q0003463": ("calculus|ratio", "limits|sequences and series"),
    "q0000561": ("hilbert spaces|operator theory", "functional analysis"),
    "q0003683": ("optimization", "lagrange multiplier"),
    "q0000582": ("calculus|partial differential equations", "dirac delta"),
    "q0000206": ("logarithms", "inequality"),
    "q0002417": ("continuity|limits|real analysis|uniform continuity", ""),
    "q0000691": ("closed form|complex analysis|real analysis|riemann zeta|sequences and series", "power series"),
    "q0002006": ("convergence divergence|divergent series|harmonic numbers|sequences and series", ""),
    "q0000258": ("analysis|boundary value problem|integral equations", "ordinary differential equations"),
    "q0002484": ("group theory|topological groups", ""),
    "q0001314": ("limits", "logarithms"),
    "q0002320": ("inequality", ""),
    "q0003654": ("distribution theory|limits|probability", "dirac delta"),
    "q0000150": ("commutative algebra|examples counterexamples|ideals|ring theory", ""),
    "q0001809": ("complex analysis", ""),
    "q0003704": ("calculus|functions|limits", ""),
    "q0001703": ("linear algebra|linear transformations|vectors", ""),
    "q0000663": ("discrete mathematics|pigeonhole principle", ""),
    "q0000970": ("dynamical systems|ordinary differential equations|systems of equations", "periodic functions"),
    "q0001796": ("algebra precalculus", "convention"),
    "q0003574": ("differential geometry|geometry|manifolds|riemannian geometry", ""),
    "q0003233": ("calculus|curvature|curves|derivatives", ""),
    "q0003413": ("analysis", "metric spaces"),
    "q0000227": ("finite fields|ideals|integral domain", "abstract algebra"),
    "q0000171": ("abstract algebra|ideals|integral domain|ring theory", "maximal and prime ideals"),
    "q0001049": ("probability|probability theory", "conditional probability|bayes theorem"),
    "q0003839": ("ordinary differential equations", "absolute value"),
    "q0000621": ("abstract algebra|group theory", "examples counterexamples"),
    "q0001816": ("combinatorics|probability", ""),
    "q0002305": ("complex analysis|polynomials", "analyticity"),
    "q0002275": ("metric spaces", "geometric group theory"),
    "q0001477": ("fake proofs|proof verification", "algebra precalculus"),
    "q0002379": ("real analysis", "metric spaces"),
    "q0003841": ("analysis|derivatives|functions|real analysis", ""),
    "q0001819": ("algorithms|integers|probability distributions|uniform distribution", "integer partitions"),
    "q0003604": ("calculus|fake proofs|limits|radicals", ""),
    "q0002527": ("algebra precalculus|sequences and series|summation", "partial fractions"),
    "q0003848": ("finance|martingales|probability|stochastic calculus|stochastic integrals", ""),
    "q0001965": ("complex analysis", "integration"),
    "q0001690": ("limits|sequences and series", "epsilon delta"),
    "q0000502": ("linear algebra|matrices|vector spaces", ""),
    "q0000288": ("algebra precalculus", ""),
    "q0002584": ("complex numbers|real numbers|roots", ""),
    "q0000189": ("linear algebra", "matrices|gaussian elimination"),
    "q0003915": ("continuity|functions|limits|real analysis", "fixed point theorems"),
    "q0003703": ("derivatives|distribution theory|partial differential equations", ""),
    "q0000692": ("combinatorics|stirling numbers", "generating functions"),
    "q0002586": ("indefinite integrals|integration", "logarithms"),
    "q0003214": ("limits", "multivariable calculus"),
    "q0002169": ("group isomorphism|linear algebra|linear transformations", "matrices"),
    "q0003353": ("sequences and series", ""),
    "q0002175": ("modules", "ring theory"),
    "q0003617": ("approximation|asymptotics|integration|mathematica", ""),
    "q0001107": ("functions|measure theory", ""),
    "q0000590": ("combinatorics|divisibility", "elementary number theory"),
    "q0003040": ("convex analysis|convex optimization", "linear programming"),
    "q0000644": ("algebraic number theory|algorithms|number theory", "diophantine equations"),
    "q0001489": ("category theory|products", "elementary set theory"),
    "q0003686": ("calculus", "derivatives|maxima minima"),
    "q0001519": ("probability|probability distributions", "order statistics"),
    "q0000494": ("asymptotics|characteristic functions|distribution theory|fourier analysis", ""),
    "q0003014": ("dynamical systems|matrix equations|ordinary differential equations", ""),
    "q0000461": ("linear algebra|matrix equations|normed spaces|vectors", "matrix calculus"),
    "q0001091": ("abstract algebra|bilinear form|diagonalization|linear algebra|modules|vector spaces", ""),
    "q0002074": ("limits|summation", "sequences and series"),
}


def main() -> None:
    path = ROOT / "data" / "processed" / "mse" / "annotation_sample.csv"
    df = pd.read_csv(path, dtype=str).fillna("")
    missing_qids = set(ANNOTATIONS) - set(df["qid"])
    if missing_qids:
        raise SystemExit(f"标注里有样本里不存在的 qid: {sorted(missing_qids)}")
    n_filled = 0
    for qid, (correct, missing) in ANNOTATIONS.items():
        mask = df["qid"] == qid
        if correct or missing:
            df.loc[mask, "correct"] = correct
            df.loc[mask, "missing"] = missing
            n_filled += 1
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"已填 {n_filled} 行 -> {path}")
    print("下一步: python scripts/03b_concept_eval.py")


if __name__ == "__main__":
    main()

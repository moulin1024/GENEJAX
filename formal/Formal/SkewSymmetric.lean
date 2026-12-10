/-!
# Skew-Symmetric Parallel Derivative & Discrete Energy Conservation

Formalizes `GENEJAX_PARALLEL_STENCIL=skew`:
  `D_s = (D - W^{-1} D^T W) / 2`  with metric weight `W = diag(w_i)`.

Working in exact scaled integer arithmetic `M_{ij} = (2 W D_s)_{ij} = w_i D_{ij} - w_j D_{ji}`,
we prove for arbitrary grid size `n`, arbitrary weights `w`, arbitrary stencil matrix `D`,
and arbitrary state vector `u`:
  1. `M` is strictly antisymmetric (`M i j + M j i = 0`).
  2. The discrete `W`-weighted quadratic energy rate vanishes identically (`quadForm n M u = 0`).

Pure Lean 4 (`Init` only, zero `sorry`, zero external dependencies).
-/

namespace GeneJAX.Formal.SkewSymmetric

/-- Finite sum `∑_{k=0}^{n-1} f k` over `Int`. -/
def sumFin : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin n f + f n

theorem sumFin_zero (n : Nat) : sumFin n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumFin, ih]

theorem sumFin_add (n : Nat) (f g : Nat → Int) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin, ih]
    omega

/-- Fubini swap of finite double sums over `0 .. m-1` and `0 .. n-1`. -/
theorem sumFin_swap (m n : Nat) (f : Nat → Nat → Int) :
    sumFin m (fun i => sumFin n (fun j => f i j)) =
    sumFin n (fun j => sumFin m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp [sumFin, sumFin_zero]
  | succ k ih =>
    simp only [sumFin, ih, ← sumFin_add]

/-- Scaled skew-symmetrized operator `(2 W D_s)_{ij} = w_i D_{ij} - w_j D_{ji}`. -/
def weightedSkewOp (w : Nat → Int) (D : Nat → Nat → Int) (i j : Nat) : Int :=
  w i * D i j - w j * D j i

/-- Discrete quadratic form `∑_i ∑_j u_i M_{ij} u_j`. -/
def quadForm (n : Nat) (M : Nat → Nat → Int) (u : Nat → Int) : Int :=
  sumFin n (fun i => sumFin n (fun j => u i * M i j * u j))

theorem weightedSkewOp_antisym (w : Nat → Int) (D : Nat → Nat → Int) (i j : Nat) :
    weightedSkewOp w D i j + weightedSkewOp w D j i = 0 := by
  unfold weightedSkewOp
  omega

theorem weightedSkewOp_diag_zero (w : Nat → Int) (D : Nat → Nat → Int) (i : Nat) :
    weightedSkewOp w D i i = 0 := by
  unfold weightedSkewOp
  omega

private theorem term_antisym (M : Nat → Nat → Int) (hskew : ∀ i j, M i j + M j i = 0)
    (u : Nat → Int) (i j : Nat) :
    u i * M i j * u j + u j * M j i * u i = 0 := by
  have hM : M j i = -M i j := by
    have := hskew i j
    omega
  rw [hM]
  have h1 : u j * (-M i j) * u i = -(u i * M i j * u j) := by
    rw [Int.mul_neg, Int.neg_mul]
    congr 1
    rw [Int.mul_comm (u j) (M i j), Int.mul_assoc, Int.mul_comm (u j) (u i), ← Int.mul_assoc,
        Int.mul_comm (M i j) (u i)]
  rw [h1]
  omega

/-- General discrete energy conservation: any antisymmetric matrix has zero quadratic form. -/
theorem discrete_energy_conservation (n : Nat) (M : Nat → Nat → Int)
    (hskew : ∀ i j, M i j + M j i = 0) (u : Nat → Int) :
    quadForm n M u = 0 := by
  have hdouble : quadForm n M u + quadForm n M u = 0 := by
    unfold quadForm
    conv =>
      lhs
      arg 2
      rw [sumFin_swap n n (fun i j => u i * M i j * u j)]
    rw [← sumFin_add]
    have hinner : ∀ i,
        sumFin n (fun j => u i * M i j * u j) + sumFin n (fun j => u j * M j i * u i) = 0 := by
      intro i
      rw [← sumFin_add]
      have hzero : (fun j => u i * M i j * u j + u j * M j i * u i) = fun _ => 0 := by
        funext j
        exact term_antisym M hskew u i j
      rw [hzero, sumFin_zero]
    have houter : (fun i => sumFin n (fun j => u i * M i j * u j) +
        sumFin n (fun j => u j * M j i * u i)) = fun _ => 0 := by
      funext i
      exact hinner i
    rw [houter, sumFin_zero]
  omega

/-- Corollary for `GENEJAX_PARALLEL_STENCIL=skew`: `<u, D_s u>_W = 0` for all `n, w, D, u`. -/
theorem skew_parallel_energy_conservation (n : Nat) (w : Nat → Int)
    (D : Nat → Nat → Int) (u : Nat → Int) :
    quadForm n (weightedSkewOp w D) u = 0 :=
  discrete_energy_conservation n (weightedSkewOp w D) (weightedSkewOp_antisym w D) u

end GeneJAX.Formal.SkewSymmetric

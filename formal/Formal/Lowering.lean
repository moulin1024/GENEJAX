/-!
# Formalization of GeneJAX Category `Phys` & Lowering Functor (Claims 4.1, 4.2, 7.1–7.3)

Pure Lean 4 (`Init` only, zero `sorry`, zero external dependencies).
Matches `docs/manual/book/claims.md`, `src/genejax/operators/`, and `src/genejax/backend/`.
-/

namespace GeneJAX.Formal.Lowering

/-- Atomic backend-neutral communication requirement (halo, reduction, or gather). -/
inductive CommKind where
  | halo (width : Nat)
  | reduction
  | gather
  deriving DecidableEq, Repr

structure CommReq where
  axis : String
  kind : CommKind
  deriving DecidableEq, Repr

/-- Join-semilattice of communication plans ``(CommPlans, joinPlan, emptyPlan)``. -/
abbrev CommPlan := List CommReq

def emptyPlan : CommPlan := []

def joinPlan (p q : CommPlan) : CommPlan := p ++ q

/-- Partial preorder ``p ≤ q``: every requirement in ``p`` is covered by ``q``. -/
def Refines (p q : CommPlan) : Prop :=
  ∀ r, r ∈ p → r ∈ q

def PlanEquiv (p q : CommPlan) : Prop :=
  Refines p q ∧ Refines q p

theorem refines_refl (p : CommPlan) : Refines p p := by
  intro r hr
  exact hr

theorem refines_trans {p q s : CommPlan} (hpq : Refines p q) (hqs : Refines q s) :
    Refines p s := by
  intro r hr
  exact hqs r (hpq r hr)

theorem bottom_refines (p : CommPlan) : Refines emptyPlan p := by
  intro r hr
  cases hr

theorem join_upper_left (p q : CommPlan) : Refines p (joinPlan p q) := by
  intro r hr
  exact List.mem_append.mpr (Or.inl hr)

theorem join_upper_right (p q : CommPlan) : Refines q (joinPlan p q) := by
  intro r hr
  exact List.mem_append.mpr (Or.inr hr)

theorem join_least {p q u : CommPlan} (hp : Refines p u) (hq : Refines q u) :
    Refines (joinPlan p q) u := by
  intro r hr
  cases List.mem_append.mp hr with
  | inl h => exact hp r h
  | inr h => exact hq r h

theorem join_idem (p : CommPlan) : PlanEquiv (joinPlan p p) p := by
  constructor
  · exact join_least (refines_refl p) (refines_refl p)
  · exact join_upper_left p p

theorem join_comm_equiv (p q : CommPlan) : PlanEquiv (joinPlan p q) (joinPlan q p) := by
  constructor
  · exact join_least (join_upper_right q p) (join_upper_left q p)
  · exact join_least (join_upper_right p q) (join_upper_left p q)

theorem join_assoc_equiv (p q s : CommPlan) :
    PlanEquiv (joinPlan (joinPlan p q) s) (joinPlan p (joinPlan q s)) := by
  constructor
  · exact join_least
      (join_least (join_upper_left p (joinPlan q s))
        (refines_trans (join_upper_left q s) (join_upper_right p (joinPlan q s))))
      (refines_trans (join_upper_right q s) (join_upper_right p (joinPlan q s)))
  · exact join_least
      (refines_trans (join_upper_left p q) (join_upper_left (joinPlan p q) s))
      (join_least
        (refines_trans (join_upper_right p q) (join_upper_left (joinPlan p q) s))
        (join_upper_right (joinPlan p q) s))

/-- Claim 4.1: forbidden execution-variant tokens in operator names. -/
def forbiddenExecutionTokens : List String :=
  ["sharded", "spmd", "window", "chunk", "partition", "pinned", "device", "host", "jax", "gpu", "cpu", "tile"]

def splitCharsOn (sep : Char) : List Char → List Char → List (List Char)
  | [], acc => if acc.isEmpty then [] else [acc.reverse]
  | c :: cs, acc =>
    if c == sep then
      if acc.isEmpty then splitCharsOn sep cs [] else acc.reverse :: splitCharsOn sep cs []
    else
      splitCharsOn sep cs (c :: acc)

def splitTokens (name : String) : List String :=
  (splitCharsOn '_' (name.data.map Char.toLower) []).map String.mk

def validOperatorName (name : String) : Bool :=
  !name.data.isEmpty && (splitTokens name).all (fun tok => !(forbiddenExecutionTokens.contains tok))

theorem claim_4_1_physical_names_valid :
    validOperatorName "static_vlasov" = true ∧
    validOperatorName "collision" = true ∧
    validOperatorName "induction" = true ∧
    validOperatorName "pre_dynamic_rhs" = true ∧
    validOperatorName "gyrokinetic_rhs" = true := by
  decide

theorem claim_4_1_execution_variants_rejected :
    validOperatorName "static_vlasov_sharded" = false ∧
    validOperatorName "spmd_collision" = false ∧
    validOperatorName "jax_induction" = false ∧
    validOperatorName "window_rhs" = false := by
  decide

/-- Morphism in category `Phys` over an additive state space `(S, addS, zeroS)`. -/
structure PhysOp (S : Type) where
  name : String
  apply : S → S
  support : CommPlan

def zeroOp {S : Type} (zeroS : S) : PhysOp S :=
  { name := "zero", apply := fun _ => zeroS, support := emptyPlan }

def idOp {S : Type} : PhysOp S :=
  { name := "identity", apply := fun x => x, support := emptyPlan }

def sumOp {S : Type} (addS : S → S → S) (f g : PhysOp S) : PhysOp S :=
  { name := f.name ++ "+" ++ g.name
    apply := fun x => addS (f.apply x) (g.apply x)
    support := joinPlan f.support g.support }

def compOp {S : Type} (outer inner : PhysOp S) : PhysOp S :=
  { name := outer.name ++ "_after_" ++ inner.name
    apply := fun x => outer.apply (inner.apply x)
    support := joinPlan inner.support outer.support }

/-- Claim 4.2 (lax communication support under sequential composition). -/
theorem claim_4_2_comp_support_lax {S : Type} (outer inner : PhysOp S) :
    Refines inner.support (compOp outer inner).support ∧
    Refines outer.support (compOp outer inner).support := by
  exact ⟨join_upper_left inner.support outer.support, join_upper_right inner.support outer.support⟩

/-- Claim 7.3 (communication support of operator sum is least upper bound of term supports). -/
theorem claim_7_3_sum_support_lub {S : Type} (addS : S → S → S) (f g : PhysOp S) (u : CommPlan) :
    Refines f.support u → Refines g.support u → Refines (sumOp addS f g).support u := by
  intro hf hg
  exact join_least hf hg

/-- Lowering functor `Pi_Lambda : Phys -> Exec` parameterized by layout `Lambda`. -/
structure LoweringFunctor (S E : Type) (addS : S → S → S) (addE : E → E → E) where
  scatter : S → E
  gather : E → S
  lower : PhysOp S → (E → E)
  /-- Claim 7.1 (Additivity): lowering a sum equals summing lowered terms. -/
  additive : ∀ (f g : PhysOp S) (e : E),
    lower (sumOp addS f g) e = addE (lower f e) (lower g e)
  /-- Claim 7.2 (Layout Naturality): scatter then execute equals execute then scatter. -/
  naturality : ∀ (f : PhysOp S) (s : S),
    lower f (scatter s) = scatter (f.apply s)
  /-- Round-trip consistency on global state. -/
  gather_scatter : ∀ (s : S), gather (scatter s) = s

/-- Consequence of Claim 7.2: advancing on a sharded layout and gathering equals global advance. -/
theorem claim_7_2_sharded_matches_global
    {S E : Type} {addS : S → S → S} {addE : E → E → E}
    (L : LoweringFunctor S E addS addE) (f : PhysOp S) (s : S) :
    L.gather (L.lower f (L.scatter s)) = f.apply s := by
  rw [L.naturality f s, L.gather_scatter (f.apply s)]

/-- Canonical single-rank (identity layout) instance proving non-vacuity of `LoweringFunctor`. -/
def singleRankLowering (S : Type) (addS : S → S → S) : LoweringFunctor S S addS addS where
  scatter := id
  gather := id
  lower := fun f => f.apply
  additive := fun _ _ _ => rfl
  naturality := fun _ _ => rfl
  gather_scatter := fun _ => rfl

end GeneJAX.Formal.Lowering

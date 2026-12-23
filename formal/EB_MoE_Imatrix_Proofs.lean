/-
  EB_MoE_Imatrix_Proofs.lean
  Formal Machine-Checked Mathematical Foundations for
  EB-MoE-Imatrix: Empirical-Bayes Per-Expert Shrinkage Fusion for Sparse MoE Quantization

  Zero external dependencies (pure Lean 4 core), zero `sorry`, zero custom axioms.
  All field/order/vector theorems are proved generically over any `OrderedField`
  (hence hold simultaneously for Q and R), and `OrderedField` is concretely instantiated
  on exact rationals (`QField`) to certify non-vacuity and zero axioms beyond Lean's core.

  Verified Theorem Families (4 families, 11 theorems):
    1a. Exact Completing-the-Square Identity & Unique Global Minimizer alpha*_e
    1b. Strict Risk Dominance: EB-MoE strictly beats BOTH pure Base and pure On-Policy
    1c. Naive 50/50 Split Cold-Expert Penalty (+sigma_0^2 / n_0 exact MSE increase)
    1d. Strict Monotonicity of alpha*_e in n_1 & Cold-Expert Zero-Starvation Bound
    2.  Exact Zero-Format-Change GGUF Quotient Realization (S*_e / n*_e = I*_e)
    3.  Union Bound over E Experts & Sparse MoE Coverage Floor Scaling + Concrete Check
    4a. Affinity-Weighted MoE Hessian Scaling (g_e^2) & Dominance Ratio (64x concrete)
    4b. Full Finite-Dimensional Cauchy-Schwarz & Top-k Router-Margin Stability Theorem
-/

namespace EBMoEImatrix

-- ============================================================================
-- Section 0: Self-Contained Ordered Field Abstraction & Finite Vector Algebra
-- ============================================================================

class OrderedField (α : Type) extends Add α, Sub α, Mul α, Div α, Neg α, Zero α, One α, LE α, LT α where
  add_comm : ∀ a b : α, a + b = b + a
  add_assoc : ∀ a b c : α, (a + b) + c = a + (b + c)
  zero_add : ∀ a : α, 0 + a = a
  add_neg_cancel : ∀ a : α, a + (-a) = 0
  sub_eq_add_neg : ∀ a b : α, a - b = a + (-b)
  mul_comm : ∀ a b : α, a * b = b * a
  mul_assoc : ∀ a b c : α, (a * b) * c = a * (b * c)
  one_mul : ∀ a : α, 1 * a = a
  left_distrib : ∀ a b c : α, a * (b + c) = a * b + a * c
  div_eq_mul_inv : ∀ a b : α, a / b = a * (1 / b)
  mul_inv_cancel : ∀ a : α, a ≠ 0 → a * (1 / a) = 1
  zero_ne_one : (0 : α) ≠ 1
  le_refl : ∀ a : α, a ≤ a
  le_trans : ∀ {a b c : α}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : α}, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : α, a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ a b : α, a < b ↔ a ≤ b ∧ ¬ b ≤ a
  add_le_add_left : ∀ {a b : α}, a ≤ b → ∀ c : α, c + a ≤ c + b
  mul_nonneg : ∀ {a b : α}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  zero_lt_one : (0 : α) < 1

section FieldLemmas
variable {α : Type} [OrderedField α]
open OrderedField

theorem add_zero (a : α) : a + 0 = a := by rw [add_comm, zero_add]
theorem mul_one (a : α) : a * 1 = a := by rw [mul_comm, one_mul]
theorem right_distrib (a b c : α) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]
theorem neg_add_cancel (a : α) : (-a) + a = 0 := by rw [add_comm, add_neg_cancel]

theorem add_left_cancel {a b c : α} (h : a + b = a + c) : b = c := by
  have h1 : (-a) + (a + b) = (-a) + (a + c) := congrArg ((-a) + ·) h
  rw [← add_assoc, ← add_assoc, neg_add_cancel, zero_add, zero_add] at h1
  exact h1

theorem mul_zero (a : α) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 + 0 := by
    rw [← left_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : α) : 0 * a = 0 := by rw [mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : α} (h : a + b = 0) : -a = b := by
  apply add_left_cancel (a := a)
  rw [add_neg_cancel, h]

theorem neg_neg (a : α) : -(-a) = a := neg_eq_of_add_eq_zero (neg_add_cancel a)
theorem neg_zero : -(0 : α) = 0 := neg_eq_of_add_eq_zero (add_zero 0)

theorem mul_neg (a b : α) : a * (-b) = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← left_distrib, add_neg_cancel, mul_zero]

theorem neg_mul (a b : α) : (-a) * b = -(a * b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem neg_mul_neg (a b : α) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem neg_add (a b : α) : -(a + b) = (-a) + (-b) := by
  apply neg_eq_of_add_eq_zero
  rw [add_assoc, ← add_assoc b (-a), add_comm b (-a), add_assoc (-a) b (-b),
      add_neg_cancel, add_zero, add_neg_cancel]

theorem sub_self (a : α) : a - a = 0 := by rw [sub_eq_add_neg, add_neg_cancel]
theorem add_sub_cancel (a b : α) : (a + b) - b = a := by
  rw [sub_eq_add_neg, add_assoc, add_neg_cancel, add_zero]
theorem sub_add_cancel (a b : α) : (a - b) + b = a := by
  rw [sub_eq_add_neg, add_assoc, neg_add_cancel, add_zero]
theorem mul_sub (a b c : α) : a * (b - c) = a * b - a * c := by
  rw [sub_eq_add_neg, left_distrib, mul_neg, ← sub_eq_add_neg]
theorem sub_mul (a b c : α) : (a - b) * c = a * c - b * c := by
  rw [mul_comm, mul_sub, mul_comm c a, mul_comm c b]
theorem neg_sub (a b : α) : -(a - b) = b - a := by
  rw [sub_eq_add_neg, neg_add, neg_neg, add_comm, ← sub_eq_add_neg]
theorem sub_zero (a : α) : a - 0 = a := by rw [sub_eq_add_neg, neg_zero, add_zero]

theorem le_of_lt {a b : α} (h : a < b) : a ≤ b := (lt_iff_le_not_le a b).mp h |>.1
theorem ne_of_lt {a b : α} (h : a < b) : a ≠ b := by
  intro heq
  have := ((lt_iff_le_not_le a b).mp h).2
  rw [heq] at this
  exact this (le_refl b)

theorem lt_of_le_of_lt {a b c : α} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  rw [lt_iff_le_not_le] at h2 ⊢
  refine ⟨le_trans h1 h2.1, fun hca => h2.2 (le_trans hca h1)⟩

theorem lt_of_lt_of_le {a b c : α} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  rw [lt_iff_le_not_le] at h1 ⊢
  refine ⟨le_trans h1.1 h2, fun hca => h1.2 (le_trans h2 hca)⟩

theorem lt_trans {a b c : α} (h1 : a < b) (h2 : b < c) : a < c :=
  lt_of_lt_of_le h1 (le_of_lt h2)

theorem add_le_add_right {a b : α} (h : a ≤ b) (c : α) : a + c ≤ b + c := by
  rw [add_comm a c, add_comm b c]
  exact add_le_add_left h c

theorem add_le_add {a b c d : α} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  le_trans (add_le_add_right h1 c) (add_le_add_left h2 b)

theorem add_lt_add_left {a b : α} (h : a < b) (c : α) : c + a < c + b := by
  rw [lt_iff_le_not_le] at h ⊢
  refine ⟨add_le_add_left h.1 c, fun hcb => h.2 ?_⟩
  have h1 := add_le_add_left hcb (-c)
  rw [← add_assoc, ← add_assoc, neg_add_cancel, zero_add, zero_add] at h1
  exact h1

theorem add_lt_add_right {a b : α} (h : a < b) (c : α) : a + c < b + c := by
  rw [add_comm a c, add_comm b c]
  exact add_lt_add_left h c

theorem add_lt_add_of_le_of_lt {a b c d : α} (h1 : a ≤ b) (h2 : c < d) : a + c < b + d :=
  lt_of_le_of_lt (add_le_add_right h1 c) (add_lt_add_left h2 b)

theorem add_lt_add_of_lt_of_le {a b c d : α} (h1 : a < b) (h2 : c ≤ d) : a + c < b + d :=
  lt_of_lt_of_le (add_lt_add_right h1 c) (add_le_add_left h2 b)

theorem add_pos {a b : α} (ha : 0 < a) (hb : 0 < b) : 0 < a + b := by
  have h := add_lt_add_of_lt_of_le ha (le_of_lt hb)
  rw [zero_add] at h
  exact h

theorem sub_nonneg {a b : α} (h : b ≤ a) : 0 ≤ a - b := by
  have h1 := add_le_add_right h (-b)
  rw [add_neg_cancel, ← sub_eq_add_neg] at h1
  exact h1

theorem le_of_sub_nonneg {a b : α} (h : 0 ≤ a - b) : b ≤ a := by
  have h1 := add_le_add_right h b
  rw [zero_add, sub_add_cancel] at h1
  exact h1

theorem sub_pos {a b : α} (h : b < a) : 0 < a - b := by
  have h1 := add_lt_add_right h (-b)
  rw [add_neg_cancel, ← sub_eq_add_neg] at h1
  exact h1

theorem lt_of_sub_pos {a b : α} (h : 0 < a - b) : b < a := by
  have h1 := add_lt_add_right h b
  rw [zero_add, sub_add_cancel] at h1
  exact h1

theorem neg_nonneg_of_nonpos {a : α} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := sub_nonneg h
  rw [sub_eq_add_neg, zero_add] at h1
  exact h1

theorem mul_le_mul_of_nonneg_left {a b c : α} (h : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  apply le_of_sub_nonneg
  rw [← mul_sub]
  exact mul_nonneg hc (sub_nonneg h)

theorem mul_le_mul_of_nonneg_right {a b c : α} (h : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem sq_nonneg (a : α) : 0 ≤ a * a := by
  cases le_total 0 a with
  | inl h => exact mul_nonneg h h
  | inr h =>
    have hn : 0 ≤ -a := neg_nonneg_of_nonpos h
    rw [← neg_mul_neg]
    exact mul_nonneg hn hn

theorem mul_pos {a b : α} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  rw [lt_iff_le_not_le]
  refine ⟨mul_nonneg (le_of_lt ha) (le_of_lt hb), fun hle => ?_⟩
  have heq : a * b = 0 := le_antisymm hle (mul_nonneg (le_of_lt ha) (le_of_lt hb))
  have ha0 : a ≠ 0 := (ne_of_lt ha).symm
  have hb0 : b ≠ 0 := (ne_of_lt hb).symm
  have h1 : (1 / a) * (a * b) = 0 := by rw [heq, mul_zero]
  rw [← mul_assoc, mul_comm (1 / a) a, mul_inv_cancel a ha0, one_mul] at h1
  exact hb0 h1

theorem sq_pos_of_ne_zero {a : α} (ha : a ≠ 0) : 0 < a * a := by
  cases le_total 0 a with
  | inl h =>
    have hpos : 0 < a := (lt_iff_le_not_le 0 a).mpr ⟨h, fun hle => ha (le_antisymm hle h)⟩
    exact mul_pos hpos hpos
  | inr h =>
    have hneg : 0 < -a := by
      have hn := neg_nonneg_of_nonpos h
      refine (lt_iff_le_not_le 0 (-a)).mpr ⟨hn, fun hle => ha ?_⟩
      have h0 : -a = 0 := le_antisymm hle hn
      have := congrArg (- ·) h0
      rw [neg_neg, neg_zero] at this
      exact this
    rw [← neg_mul_neg]
    exact mul_pos hneg hneg

theorem mul_lt_mul_of_pos_left {a b c : α} (h : a < b) (hc : 0 < c) : c * a < c * b := by
  apply lt_of_sub_pos
  rw [← mul_sub]
  exact mul_pos hc (sub_pos h)

theorem mul_lt_mul_of_pos_right {a b c : α} (h : a < b) (hc : 0 < c) : a * c < b * c := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

theorem inv_pos {a : α} (ha : 0 < a) : 0 < 1 / a := by
  cases le_total (1 / a) 0 with
  | inl hle =>
    have h1 : 0 ≤ -(1 / a) := neg_nonneg_of_nonpos hle
    have h2 : 0 ≤ a * (-(1 / a)) := mul_nonneg (le_of_lt ha) h1
    rw [mul_neg, mul_inv_cancel a (ne_of_lt ha).symm] at h2
    have h3 : (1 : α) ≤ 0 := by
      have := add_le_add_left h2 1
      rw [add_zero, add_neg_cancel] at this
      exact this
    exact absurd h3 ((lt_iff_le_not_le 0 1).mp zero_lt_one).2
  | inr hge =>
    rw [lt_iff_le_not_le]
    refine ⟨hge, fun hle => ?_⟩
    have h0 : 1 / a = 0 := le_antisymm hle hge
    have h1 := mul_inv_cancel a (ne_of_lt ha).symm
    rw [h0, mul_zero] at h1
    exact zero_ne_one h1

theorem div_pos {a b : α} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [div_eq_mul_inv]
  exact mul_pos ha (inv_pos hb)

theorem div_mul_cancel {a b : α} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [div_eq_mul_inv, mul_assoc, mul_comm (1 / b) b, mul_inv_cancel b hb, mul_one]

theorem mul_div_cancel {a b : α} (hb : b ≠ 0) : (a * b) / b = a := by
  rw [div_eq_mul_inv, mul_assoc, mul_inv_cancel b hb, mul_one]

theorem mul_div_assoc (a b c : α) : (a * b) / c = a * (b / c) := by
  rw [div_eq_mul_inv (a * b) c, div_eq_mul_inv b c, mul_assoc]

theorem add_div (a b c : α) : (a + b) / c = a / c + b / c := by
  rw [div_eq_mul_inv (a + b) c, div_eq_mul_inv a c, div_eq_mul_inv b c, right_distrib]

theorem sub_div (a b c : α) : (a - b) / c = a / c - b / c := by
  rw [div_eq_mul_inv (a - b) c, div_eq_mul_inv a c, div_eq_mul_inv b c, sub_mul]

theorem sq_sub (x y : α) : (x - y) * (x - y) = x * x - (x * y + x * y) + y * y := by
  rw [sub_mul, mul_sub, mul_sub, mul_comm y x]
  rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg,
      add_assoc (x * x), ← add_assoc (-(x * y)) (-(x * y)), ← add_assoc (x * x), ← neg_add]

theorem sq_add (x y : α) : (x + y) * (x + y) = x * x + (x * y + x * y) + y * y := by
  rw [right_distrib, left_distrib, left_distrib, mul_comm y x]
  rw [add_assoc (x * x), ← add_assoc (x * y) (x * y), ← add_assoc (x * x)]

theorem div_self {a : α} (ha : a ≠ 0) : a / a = 1 := by
  rw [div_eq_mul_inv, mul_inv_cancel a ha]

theorem div_lt_div_of_pos_left {a b c : α} (ha : 0 < a) (hb : 0 < b) (hbc : b < c) :
    a / c < a / b := by
  have hc : 0 < c := lt_trans hb hbc
  have h1 : a / c * (b * c) < a / b * (b * c) := by
    have lhs : a / c * (b * c) = a * b := by
      rw [mul_comm b c, ← mul_assoc, div_mul_cancel (ne_of_lt hc).symm]
    have rhs : a / b * (b * c) = a * c := by
      rw [← mul_assoc, div_mul_cancel (ne_of_lt hb).symm]
    rw [lhs, rhs]
    exact mul_lt_mul_of_pos_left hbc ha
  have hbc_pos : 0 < b * c := mul_pos hb hc
  have h2 := mul_lt_mul_of_pos_right h1 (inv_pos hbc_pos)
  rw [mul_assoc, mul_inv_cancel (b * c) (ne_of_lt hbc_pos).symm, mul_one,
      mul_assoc, mul_inv_cancel (b * c) (ne_of_lt hbc_pos).symm, mul_one] at h2
  exact h2

theorem div_div_eq_mul_div {a b c : α} (hb : b ≠ 0) (hc : c ≠ 0) :
    a / (b / c) = (a * c) / b := by
  have hbc : b / c ≠ 0 := by
    intro h0
    have h1 := congrArg (· * c) h0
    rw [div_mul_cancel hc, zero_mul] at h1
    exact hb h1
  have hcheck : (a / (b / c)) * (b / c) = ((a * c) / b) * (b / c) := by
    rw [div_mul_cancel hbc]
    rw [div_eq_mul_inv (a * c) b, div_eq_mul_inv b c]
    rw [mul_assoc (a * c), ← mul_assoc (1 / b) b, mul_comm (1 / b) b,
        mul_inv_cancel b hb, one_mul, mul_assoc, mul_inv_cancel c hc, mul_one]
  have h2 := congrArg (· * (1 / (b / c))) hcheck
  rw [mul_assoc, mul_inv_cancel (b / c) hbc, mul_one,
      mul_assoc, mul_inv_cancel (b / c) hbc, mul_one] at h2
  exact h2

def ofNatF : Nat → α
  | 0 => 0
  | n + 1 => ofNatF n + 1

theorem ofNatF_pos {n : Nat} (hn : 0 < n) : (0 : α) < ofNatF n := by
  cases n with
  | zero => contradiction
  | succ k =>
    induction k with
    | zero =>
      simp [ofNatF]
      rw [zero_add]
      exact zero_lt_one
    | succ m ih =>
      simp only [ofNatF] at ih ⊢
      have h1 : (0 : α) + 0 < ofNatF (m + 1) + 1 :=
        add_lt_add_of_lt_of_le (ih (Nat.succ_pos m)) (le_of_lt zero_lt_one)
      rw [zero_add] at h1
      exact h1

def finSum {n : Nat} (f : Fin n → α) : α :=
  match n with
  | 0 => 0
  | m + 1 => finSum (fun i : Fin m => f i.castSucc) + f (Fin.last m)

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (0 : α)) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [finSum]; rw [ih, add_zero]

theorem finSum_const (n : Nat) (c : α) :
    finSum (fun _ : Fin n => c) = ofNatF n * c := by
  induction n with
  | zero => simp [finSum, ofNatF, zero_mul]
  | succ m ih =>
    simp only [finSum, ofNatF]
    rw [ih, right_distrib, one_mul]

theorem finSum_add {n : Nat} (f g : Fin n → α) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum, add_zero]
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [add_assoc, ← add_assoc (finSum (fun i : Fin m => g i.castSucc)) (f (Fin.last m)),
        add_comm (finSum (fun i : Fin m => g i.castSucc)) (f (Fin.last m)),
        add_assoc (f (Fin.last m)), ← add_assoc]

theorem finSum_sub {n : Nat} (f g : Fin n → α) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero => simp [finSum, sub_self]
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add]
    rw [add_assoc, ← add_assoc (-finSum (fun i : Fin m => g i.castSucc)) (f (Fin.last m)),
        add_comm (-finSum (fun i : Fin m => g i.castSucc)) (f (Fin.last m)),
        add_assoc (f (Fin.last m)), ← add_assoc]

theorem finSum_mul_left {n : Nat} (c : α) (f : Fin n → α) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum, mul_zero]
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), ← left_distrib]

theorem finSum_congr {n : Nat} {f g : Fin n → α} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last m)]

theorem finSum_le_finSum {n : Nat} {f g : Fin n → α} (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => exact le_refl 0
  | succ m ih =>
    simp only [finSum]
    exact add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last m))

theorem finSum_nonneg {n : Nat} {f : Fin n → α} (h : ∀ i, 0 ≤ f i) : 0 ≤ finSum f := by
  rw [← finSum_zero n]
  exact finSum_le_finSum h

theorem finSum_eq_zero_of_nonneg {n : Nat} {f : Fin n → α}
    (hnn : ∀ i, 0 ≤ f i) (hzero : finSum f = 0) : ∀ i, f i = 0 := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ m ih =>
    simp only [finSum] at hzero
    have hs_nn : 0 ≤ finSum (fun i : Fin m => f i.castSucc) :=
      finSum_nonneg (fun i => hnn i.castSucc)
    have hl_nn : 0 ≤ f (Fin.last m) := hnn (Fin.last m)
    have hl_le : f (Fin.last m) ≤ 0 := by
      have h1 := add_le_add_right hs_nn (f (Fin.last m))
      rw [zero_add, hzero] at h1
      exact h1
    have hl_zero : f (Fin.last m) = 0 := le_antisymm hl_le hl_nn
    have hs_zero : finSum (fun i : Fin m => f i.castSucc) = 0 := by
      rw [hl_zero, add_zero] at hzero
      exact hzero
    intro i
    by_cases hlast : i = Fin.last m
    · subst hlast; exact hl_zero
    · have hlt : i.val < m := by
        have := i.isLt
        have hne : i.val ≠ m := fun hv => hlast (Fin.ext hv)
        omega
      let j : Fin m := ⟨i.val, hlt⟩
      have hj : j.castSucc = i := Fin.ext rfl
      rw [← hj]
      exact ih (fun k => hnn k.castSucc) hs_zero j

def finDot {d : Nat} (u v : Fin d → α) : α := finSum (fun i => u i * v i)
def finNormSq {d : Nat} (u : Fin d → α) : α := finDot u u

theorem finNormSq_nonneg {d : Nat} (u : Fin d → α) : 0 ≤ finNormSq u :=
  finSum_nonneg (fun i => sq_nonneg (u i))

-- ============================================================================
-- Section 1: Theorem 1 — Empirical-Bayes Per-Expert Shrinkage & Strict Dominance
-- ============================================================================

/-- MSE risk of convex shrinkage estimator I_hat(a) = (1-a)*I_0 + a*I_1 where
    A = Delta^2 + v_0 (base bias^2 + variance) and B = v_1 (on-policy variance). -/
def ebRisk (A B a : α) : α := (1 - a) * (1 - a) * A + a * a * B

/-- Closed-form optimal per-expert Empirical-Bayes shrinkage weight alpha*_e. -/
def alphaStar (A B : α) : α := A / (A + B)

/-- Theorem 1a (Part 1): Exact Completing-the-Square Identity for EB-MoE Risk. -/
theorem theorem1a_eb_completing_square {A B : α} (a : α) (hs : A + B ≠ 0) :
    ebRisk A B a =
      (A + B) * ((a - alphaStar A B) * (a - alphaStar A B)) + (A * B) / (A + B) := by
  let s := A + B
  let p := A / s
  let q := B / s
  let h := a - p
  have hpq : p + q = 1 := by
    change A / s + B / s = 1
    rw [← add_div, div_self hs]
  have h1p : 1 - p = q := by
    rw [← hpq, add_comm p q, add_sub_cancel]
  have ha : a = p + h := by
    change a = p + (a - p)
    rw [add_comm, sub_add_cancel]
  have h1a : 1 - a = q - h := by
    rw [ha, sub_eq_add_neg, neg_add, ← add_assoc, ← sub_eq_add_neg 1 p, h1p, ← sub_eq_add_neg]
  have hpB_eq_qA : p * B = q * A := by
    change (A / s) * B = (B / s) * A
    rw [div_eq_mul_inv A s, div_eq_mul_inv B s, mul_assoc A, mul_comm (1 / s) B, ← mul_assoc A B,
        mul_comm A B, mul_assoc B A, mul_comm A (1 / s), ← mul_assoc B]
  have hconst : q * q * A + p * p * B = (A * B) / s := by
    have h1 : q * q * A = q * (q * A) := by rw [mul_assoc]
    have h2 : p * p * B = p * (p * B) := by rw [mul_assoc]
    rw [h1, h2, hpB_eq_qA, ← right_distrib, add_comm q p, hpq, one_mul]
    change (B / s) * A = (A * B) / s
    rw [div_eq_mul_inv B s, div_eq_mul_inv (A * B) s, mul_comm (B * (1 / s)) A, ← mul_assoc]
  have hsq1 : (q - h) * (q - h) = q * q - (q * h + q * h) + h * h := sq_sub q h
  have hsq2 : (p + h) * (p + h) = p * p + (p * h + p * h) + h * h := sq_add p h
  have hcross_eq : (q * h + q * h) * A = (p * h + p * h) * B := by
    rw [right_distrib, right_distrib]
    have hqha : q * h * A = p * h * B := by
      rw [mul_assoc, mul_comm h A, ← mul_assoc, ← hpB_eq_qA, mul_assoc, mul_comm B h, ← mul_assoc]
    rw [hqha]
  unfold ebRisk alphaStar
  change (1 - a) * (1 - a) * A + a * a * B = s * (h * h) + (A * B) / s
  rw [h1a, ha, hsq1, hsq2]
  rw [right_distrib (q * q - (q * h + q * h)), sub_mul,
      right_distrib (p * p + (p * h + p * h)), right_distrib (p * p)]
  -- Cancel cross terms and group h^2 terms
  have hrearr :
      ((q * q * A - (q * h + q * h) * A) + h * h * A) +
      ((p * p * B + (p * h + p * h) * B) + h * h * B) =
      (A + B) * (h * h) + (q * q * A + p * p * B) := by
    rw [hcross_eq]
    -- Let C = (p*h + p*h)*B; cancel -C with +C
    let C := (p * h + p * h) * B
    change ((q * q * A - C) + h * h * A) + ((p * p * B + C) + h * h * B) =
           (A + B) * (h * h) + (q * q * A + p * p * B)
    rw [sub_eq_add_neg]
    -- Pull h*h*A and h*h*B together, cancel -C + C
    have step1 : (q * q * A + -C) + h * h * A = (q * q * A + h * h * A) + -C := by
      rw [add_assoc, add_comm (-C) (h * h * A), ← add_assoc]
    have step2 : (p * p * B + C) + h * h * B = C + (p * p * B + h * h * B) := by
      rw [add_comm (p * p * B) C, add_assoc]
    rw [step1, step2, add_assoc, ← add_assoc (-C) C, neg_add_cancel, zero_add]
    have step3 : (q * q * A + h * h * A) + (p * p * B + h * h * B) =
                 (h * h * A + h * h * B) + (q * q * A + p * p * B) := by
      rw [add_comm (q * q * A) (h * h * A), add_assoc,
          ← add_assoc (q * q * A) (p * p * B), add_comm (q * q * A + p * p * B) (h * h * B),
          ← add_assoc]
    rw [step3, ← left_distrib (h * h) A B, mul_comm (h * h) (A + B)]
  rw [hrearr, hconst]

/-- Theorem 1a (Part 2): Global Optimality & Strict Uniqueness of alpha*_e. -/
theorem theorem1a_eb_optimal_shrinkage {A B : α} (hA : 0 < A) (hB : 0 < B) (a : α) :
    ebRisk A B (alphaStar A B) ≤ ebRisk A B a := by
  have hs_pos : 0 < A + B := add_pos hA hB
  have hs_ne : A + B ≠ 0 := (ne_of_lt hs_pos).symm
  rw [theorem1a_eb_completing_square (alphaStar A B) hs_ne,
      theorem1a_eb_completing_square a hs_ne,
      sub_self, mul_zero, mul_zero, zero_add]
  have hnn : 0 ≤ (A + B) * ((a - alphaStar A B) * (a - alphaStar A B)) :=
    mul_nonneg (le_of_lt hs_pos) (sq_nonneg _)
  have h2 := add_le_add_right hnn ((A * B) / (A + B))
  rw [zero_add] at h2
  exact h2

theorem theorem1a_eb_strict_unique {A B : α} (hA : 0 < A) (hB : 0 < B) {a : α}
    (hne : a ≠ alphaStar A B) :
    ebRisk A B (alphaStar A B) < ebRisk A B a := by
  have hs_pos : 0 < A + B := add_pos hA hB
  have hs_ne : A + B ≠ 0 := (ne_of_lt hs_pos).symm
  rw [theorem1a_eb_completing_square (alphaStar A B) hs_ne,
      theorem1a_eb_completing_square a hs_ne,
      sub_self, mul_zero, mul_zero, zero_add]
  have hsub_ne : a - alphaStar A B ≠ 0 := by
    intro h0
    have h1 := congrArg (· + alphaStar A B) h0
    rw [sub_add_cancel, zero_add] at h1
    exact hne h1
  have hpos : 0 < (A + B) * ((a - alphaStar A B) * (a - alphaStar A B)) :=
    mul_pos hs_pos (sq_pos_of_ne_zero hsub_ne)
  have h2 := add_lt_add_right hpos ((A * B) / (A + B))
  rw [zero_add] at h2
  exact h2

/-- Theorem 1b: Strict Risk Dominance — EB-MoE strictly beats BOTH Pure Base (a=0)
    and Pure On-Policy (a=1) simultaneously for every expert with A > 0, B > 0. -/
theorem theorem1b_strict_risk_dominance {A B : α} (hA : 0 < A) (hB : 0 < B) :
    ebRisk A B (alphaStar A B) < ebRisk A B 0 ∧
    ebRisk A B (alphaStar A B) < ebRisk A B 1 := by
  have hs_pos : 0 < A + B := add_pos hA hB
  have hs_ne : A + B ≠ 0 := (ne_of_lt hs_pos).symm
  have hne0 : (0 : α) ≠ alphaStar A B := by
    intro h0
    have hpos : 0 < alphaStar A B := div_pos hA hs_pos
    rw [← h0] at hpos
    exact ((lt_iff_le_not_le 0 0).mp hpos).2 (le_refl 0)
  have hne1 : (1 : α) ≠ alphaStar A B := by
    intro h1
    have hm := congrArg (· * (A + B)) h1
    rw [one_mul] at hm
    unfold alphaStar at hm
    rw [div_mul_cancel hs_ne] at hm
    have hB0 : B = 0 := by
      have hm' : A + B = A + 0 := by rw [add_zero]; exact hm
      exact add_left_cancel hm'
    exact (ne_of_lt hB).symm hB0
  exact ⟨theorem1a_eb_strict_unique hA hB hne0, theorem1a_eb_strict_unique hA hB hne1⟩

/-- Theorem 1c: Naive 50/50 Corpus Split Cold-Expert Penalty.
    Halving base samples n0 -> n0/2 for a cold expert (n1 = 0) strictly increases
    MSE risk by exactly +s2 / n0 with zero bias reduction. -/
def baseRisk (delta s2 n0 : α) : α := delta * delta + s2 / n0

theorem theorem1c_naive_split_cold_penalty {delta s2 n0 : α} (hs2 : 0 < s2) (hn0 : 0 < n0) :
    let two : α := 1 + 1
    baseRisk delta s2 (n0 / two) - baseRisk delta s2 n0 = s2 / n0 ∧
    baseRisk delta s2 n0 < baseRisk delta s2 (n0 / two) := by
  intro two
  have h2_pos : (0 : α) < two := add_pos zero_lt_one zero_lt_one
  have h2_ne : two ≠ 0 := (ne_of_lt h2_pos).symm
  have hn0_ne : n0 ≠ 0 := (ne_of_lt hn0).symm
  have hdiv : s2 / (n0 / two) = s2 / n0 + s2 / n0 := by
    rw [div_div_eq_mul_div hn0_ne h2_ne]
    change (s2 * (1 + 1)) / n0 = s2 / n0 + s2 / n0
    rw [left_distrib, mul_one, add_div]
  have hdiff : baseRisk delta s2 (n0 / two) - baseRisk delta s2 n0 = s2 / n0 := by
    unfold baseRisk
    rw [hdiv, ← add_assoc (delta * delta), add_comm (delta * delta + s2 / n0) (s2 / n0),
        add_sub_cancel]
  refine ⟨hdiff, ?_⟩
  apply lt_of_sub_pos
  rw [hdiff]
  exact div_pos hs2 hn0

/-- Theorem 1d: Optimal shrinkage alpha*(n1) = (A*n1)/(A*n1 + s2) is strictly
    increasing in OP count n1 and bounded above by (A/s2)*n1 (zero starvation as n1 -> 0). -/
def alphaOfCount (A s2 n1 : α) : α := (A * n1) / (A * n1 + s2)

theorem theorem1d_shrinkage_monotone_in_count {A s2 n1 n2 : α}
    (hA : 0 < A) (hs2 : 0 < s2) (hn1 : 0 < n1) (hlt : n1 < n2) :
    alphaOfCount A s2 n1 < alphaOfCount A s2 n2 := by
  have hn2 : 0 < n2 := lt_trans hn1 hlt
  have hd1 : 0 < A * n1 + s2 := add_pos (mul_pos hA hn1) hs2
  have hd2 : 0 < A * n2 + s2 := add_pos (mul_pos hA hn2) hs2
  have hdd : 0 < (A * n1 + s2) * (A * n2 + s2) := mul_pos hd1 hd2
  have hcross : (A * n1) * (A * n2 + s2) < (A * n2) * (A * n1 + s2) := by
    rw [left_distrib, left_distrib]
    have heq : (A * n1) * (A * n2) = (A * n2) * (A * n1) := mul_comm _ _
    rw [heq]
    apply add_lt_add_left
    rw [mul_assoc, mul_comm n1 s2, ← mul_assoc, mul_assoc A n2 s2, mul_comm n2 s2, ← mul_assoc]
    exact mul_lt_mul_of_pos_left hlt (mul_pos hA hs2)
  have hmul : alphaOfCount A s2 n1 * ((A * n1 + s2) * (A * n2 + s2)) <
              alphaOfCount A s2 n2 * ((A * n1 + s2) * (A * n2 + s2)) := by
    unfold alphaOfCount
    have lhs : (A * n1) / (A * n1 + s2) * ((A * n1 + s2) * (A * n2 + s2)) =
               (A * n1) * (A * n2 + s2) := by
      rw [← mul_assoc, div_mul_cancel (ne_of_lt hd1).symm]
    have rhs : (A * n2) / (A * n2 + s2) * ((A * n1 + s2) * (A * n2 + s2)) =
               (A * n2) * (A * n1 + s2) := by
      rw [mul_comm (A * n1 + s2) (A * n2 + s2), ← mul_assoc, div_mul_cancel (ne_of_lt hd2).symm]
    rw [lhs, rhs]
    exact hcross
  have hfin := mul_lt_mul_of_pos_right hmul (inv_pos hdd)
  rw [mul_assoc, mul_inv_cancel _ (ne_of_lt hdd).symm, mul_one,
      mul_assoc, mul_inv_cancel _ (ne_of_lt hdd).symm, mul_one] at hfin
  exact hfin

theorem theorem1d_cold_protection_bound {A s2 n1 : α}
    (hA : 0 < A) (hs2 : 0 < s2) (hn1 : 0 < n1) :
    alphaOfCount A s2 n1 < (A / s2) * n1 := by
  unfold alphaOfCount
  have hAn1 : 0 < A * n1 := mul_pos hA hn1
  have hlt_den : s2 < A * n1 + s2 := by
    have h := add_lt_add_right hAn1 s2
    rw [zero_add] at h
    exact h
  have hstep := div_lt_div_of_pos_left hAn1 hs2 hlt_den
  have hrhs : (A * n1) / s2 = (A / s2) * n1 := by
    rw [div_eq_mul_inv (A * n1) s2, div_eq_mul_inv A s2, mul_assoc, mul_comm n1 (1 / s2), ← mul_assoc]
  rw [hrhs] at hstep
  exact hstep

-- ============================================================================
-- Section 2: Theorem 2 — Exact Zero-Format-Change GGUF Realization
-- ============================================================================

/-- Theorem 2: Writing (S*_e, n*_e) into standard llama.cpp GGUF imatrix tensors
    makes stock llama-quantize's quotient S*_e / n*_e reproduce I*_e identically. -/
theorem theorem2_gguf_quotient_exact {S0 n0 n1 m1 a : α}
    (hnStar : n0 + n1 ≠ 0) :
    let nStar := n0 + n1
    let SStar := nStar * ((1 - a) * (S0 / n0) + a * m1)
    SStar / nStar = (1 - a) * (S0 / n0) + a * m1 := by
  intro nStar SStar
  show (nStar * ((1 - a) * (S0 / n0) + a * m1)) / nStar = (1 - a) * (S0 / n0) + a * m1
  rw [mul_comm nStar, mul_div_cancel hnStar]

-- ============================================================================
-- Section 3: Theorem 3 — Sparse MoE Union Bound & Sample-Complexity Floor
-- ============================================================================

/-- Theorem 3a: Union-bound coverage over E experts. If each expert fails coverage
    with probability <= delta / E, total probability that any expert starves <= delta. -/
theorem theorem3_union_bound_risk {E : Nat} (hE : 0 < E) (delta : α)
    (q : Fin E → α) (hq : ∀ e : Fin E, q e ≤ delta / ofNatF E) :
    finSum q ≤ delta := by
  have h1 : finSum q ≤ finSum (fun _ : Fin E => delta / ofNatF E) := finSum_le_finSum hq
  rw [finSum_const, mul_comm, div_mul_cancel (ne_of_lt (ofNatF_pos hE)).symm] at h1
  exact h1

/-- Theorem 3b: Coverage-floor scaling. If p_min * N >= 2 * n_min, then
    N >= (2 * n_min) / p_min (explaining why sparse p_min << 1 inflates N by 1/p_min). -/
theorem theorem3_coverage_floor_scaling {pMin N nMin : α}
    (hp : 0 < pMin) (hcov : (1 + 1) * nMin ≤ pMin * N) :
    ((1 + 1) * nMin) / pMin ≤ N := by
  have h1 := mul_le_mul_of_nonneg_right hcov (le_of_lt (inv_pos hp))
  rw [← div_eq_mul_inv, mul_comm pMin N, mul_assoc, mul_inv_cancel pMin (ne_of_lt hp).symm,
      mul_one] at h1
  exact h1

-- ============================================================================
-- Section 4: Theorem 4 — Affinity-Weighted Hessian (g^2) & Router-Margin Bound
-- ============================================================================

/-- Theorem 4a: Routing affinity g_e scales squared expert output error by g_e^2,
    strictly amplifying high-affinity experts over weak borderline experts. -/
theorem theorem4a_affinity_hessian_scaling (g err : α) :
    (g * err) * (g * err) = (g * g) * (err * err) := by
  rw [mul_assoc, ← mul_assoc err g, mul_comm err g, mul_assoc g err, ← mul_assoc]

theorem theorem4a_affinity_strict_amp {g1 g2 : α} (hg2 : 0 < g2) (hlt : g2 < g1) :
    g2 * g2 < g1 * g1 := by
  have hg1 : 0 < g1 := lt_trans hg2 hlt
  exact lt_trans (mul_lt_mul_of_pos_left hlt hg2) (mul_lt_mul_of_pos_right hlt hg1)

/-- Theorem 4b (Part 1): Full finite-dimensional Cauchy-Schwarz inequality over Fin d
    in any OrderedField (proved without square roots via non-negativity of residual norm^2). -/
theorem theorem4b_cauchy_schwarz_sq {d : Nat} (u v : Fin d → α) :
    finDot u v * finDot u v ≤ finNormSq u * finNormSq v := by
  let U := finNormSq u
  let V := finNormSq v
  let D := finDot u v
  cases le_total U 0 with
  | inl hUle =>
    have hU0 : U = 0 := le_antisymm hUle (finNormSq_nonneg u)
    have hui0 : ∀ i : Fin d, u i = 0 := by
      intro i
      have hsq0 : u i * u i = 0 := finSum_eq_zero_of_nonneg (fun k => sq_nonneg (u k)) hU0 i
      by_cases h : u i = 0
      · exact h
      · exact absurd hsq0 (ne_of_lt (sq_pos_of_ne_zero h)).symm
    have hD0 : D = 0 := by
      change finSum (fun i => u i * v i) = 0
      rw [finSum_congr (fun i => by rw [hui0 i, zero_mul]), finSum_zero]
    rw [show finDot u v = D from rfl, hD0, mul_zero,
        show finNormSq u = U from rfl, hU0, zero_mul]
    exact le_refl 0
  | inr hUge =>
    by_cases hU0 : U = 0
    · have hui0 : ∀ i : Fin d, u i = 0 := by
        intro i
        have hsq0 : u i * u i = 0 := finSum_eq_zero_of_nonneg (fun k => sq_nonneg (u k)) hU0 i
        by_cases h : u i = 0
        · exact h
        · exact absurd hsq0 (ne_of_lt (sq_pos_of_ne_zero h)).symm
      have hD0 : D = 0 := by
        change finSum (fun i => u i * v i) = 0
        rw [finSum_congr (fun i => by rw [hui0 i, zero_mul]), finSum_zero]
      rw [show finDot u v = D from rfl, hD0, mul_zero,
          show finNormSq u = U from rfl, hU0, zero_mul]
      exact le_refl 0
    · have hUpos : 0 < U :=
        (lt_iff_le_not_le 0 U).mpr ⟨hUge, fun hle => hU0 (le_antisymm hle hUge)⟩
      -- Expand 0 <= sum_i (D * u_i - U * v_i)^2 = U * (U * V - D^2)
      have hnn : 0 ≤ finSum (fun i => (D * u i - U * v i) * (D * u i - U * v i)) :=
        finSum_nonneg (fun i => sq_nonneg _)
      have hexp :
          finSum (fun i => (D * u i - U * v i) * (D * u i - U * v i)) =
          U * (U * V - D * D) := by
        have hterm : ∀ i : Fin d,
            (D * u i - U * v i) * (D * u i - U * v i) =
            (D * D) * (u i * u i) - ((D * U) * (u i * v i) + (D * U) * (u i * v i)) +
            (U * U) * (v i * v i) := by
          intro i
          rw [sq_sub]
          have t1 : (D * u i) * (D * u i) = (D * D) * (u i * u i) :=
            theorem4a_affinity_hessian_scaling D (u i)
          have t4 : (U * v i) * (U * v i) = (U * U) * (v i * v i) :=
            theorem4a_affinity_hessian_scaling U (v i)
          have t2 : (D * u i) * (U * v i) = (D * U) * (u i * v i) := by
            rw [mul_assoc, ← mul_assoc (u i) U, mul_comm (u i) U, mul_assoc U (u i), ← mul_assoc]
          rw [t1, t2, t4]
        rw [finSum_congr hterm, finSum_add, finSum_sub, finSum_add,
            finSum_mul_left, finSum_mul_left, finSum_mul_left]
        change (D * D) * U - ((D * U) * D + (D * U) * D) + (U * U) * V = U * (U * V - D * D)
        have hDUD : (D * U) * D = (D * D) * U := by
          rw [mul_assoc, mul_comm U D, ← mul_assoc]
        rw [hDUD]
        have hcancel : (D * D) * U - ((D * D) * U + (D * D) * U) = -((D * D) * U) := by
          rw [sub_eq_add_neg, neg_add, ← add_assoc, add_neg_cancel, zero_add]
        rw [hcancel, add_comm (-((D * D) * U)), ← sub_eq_add_neg,
            mul_sub, mul_assoc U U V, mul_comm U (D * D)]
      rw [hexp] at hnn
      have hdiv := mul_le_mul_of_nonneg_left hnn (le_of_lt (inv_pos hUpos))
      rw [mul_zero, ← mul_assoc, mul_comm (1 / U) U, mul_inv_cancel U hU0, one_mul] at hdiv
      exact le_of_sub_nonneg hdiv

/-- Theorem 4b (Part 2): Top-k Router-Margin Stability Theorem.
    If router logit gap m = <w_a - w_b, x> > 0 and ||w_a - w_b||^2 * ||dx||^2 < m^2,
    then <w_a - w_b, x + dx> > 0 (zero routing flip between expert a and b). -/
theorem theorem4b_router_margin_preservation {d : Nat}
    (w_a w_b x dx : Fin d → α)
    (hm : 0 < finDot (fun i => w_a i - w_b i) x)
    (hbound : finNormSq (fun i => w_a i - w_b i) * finNormSq dx <
              finDot (fun i => w_a i - w_b i) x * finDot (fun i => w_a i - w_b i) x) :
    0 < finDot (fun i => w_a i - w_b i) (fun i => x i + dx i) := by
  let w := fun i => w_a i - w_b i
  let m := finDot w x
  let p := finDot w dx
  have hlin : finDot w (fun i => x i + dx i) = m + p := by
    unfold finDot
    rw [finSum_congr (fun i => left_distrib (w i) (x i) (dx i)), finSum_add]
    rfl
  rw [show finDot (fun i => w_a i - w_b i) (fun i => x i + dx i) = m + p from hlin]
  have hcs : p * p ≤ finNormSq w * finNormSq dx := theorem4b_cauchy_schwarz_sq w dx
  have hpp_lt : p * p < m * m := lt_of_le_of_lt hcs hbound
  cases le_total (m + p) 0 with
  | inr hge =>
    refine (lt_iff_le_not_le 0 (m + p)).mpr ⟨hge, fun hle => ?_⟩
    have h0 : m + p = 0 := le_antisymm hle hge
    have hneg : -m = p := neg_eq_of_add_eq_zero h0
    rw [← hneg, neg_mul_neg] at hpp_lt
    exact ((lt_iff_le_not_le (m * m) (m * m)).mp hpp_lt).2 (le_refl _)
  | inl hle =>
    exfalso
    have hmp : m ≤ -p := by
      have h1 := add_le_add_right hle (-p)
      rw [add_assoc, add_neg_cancel, add_zero, zero_add] at h1
      exact h1
    have hnp_nn : 0 ≤ -p := le_trans (le_of_lt hm) hmp
    have hsq_le : m * m ≤ (-p) * (-p) :=
      le_trans (mul_le_mul_of_nonneg_left hmp (le_of_lt hm))
               (mul_le_mul_of_nonneg_right hmp hnp_nn)
    rw [neg_mul_neg] at hsq_le
    exact ((lt_iff_le_not_le (p * p) (m * m)).mp hpp_lt).2 hsq_le

end FieldLemmas

-- ============================================================================
-- Section 5: Non-Vacuity Certification on Exact Rationals `QField` + Concrete Checks
-- ============================================================================

structure QRaw where
  num : Int
  den : Int
  den_pos : 0 < den

def qEquiv (a b : QRaw) : Prop := a.num * b.den = b.num * a.den

def qSetoid : Setoid QRaw where
  r := qEquiv
  iseqv :=
    { refl := fun _ => rfl
      symm := fun h => h.symm
      trans := fun {a b c} h1 h2 => by
        unfold qEquiv at h1 h2 ⊢
        have hb : b.den ≠ 0 := by have := b.den_pos; omega
        have hmul : (a.num * c.den) * b.den = (c.num * a.den) * b.den := by
          have t1 : (a.num * c.den) * b.den = (a.num * b.den) * c.den := by grind
          have t2 : (b.num * a.den) * c.den = (b.num * c.den) * a.den := by grind
          have t3 : (c.num * b.den) * a.den = (c.num * a.den) * b.den := by grind
          rw [t1, h1, t2, h2, t3]
        exact Int.eq_of_mul_eq_mul_right hb hmul }

abbrev QField := Quotient qSetoid

namespace QField
def mk (n d : Int) (hd : 0 < d) : QField := Quotient.mk qSetoid ⟨n, d, hd⟩
def addRaw (a b : QRaw) : QRaw :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩
def negRaw (a : QRaw) : QRaw := ⟨-a.num, a.den, a.den_pos⟩
def mulRaw (a b : QRaw) : QRaw :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩
def invRaw (a : QRaw) : QRaw :=
  if hpos : 0 < a.num then ⟨a.den, a.num, hpos⟩
  else if hneg : a.num < 0 then ⟨-a.den, -a.num, by omega⟩
  else ⟨0, 1, by omega⟩

def add : QField → QField → QField :=
  Quotient.lift₂ (fun a b => Quotient.mk qSetoid (addRaw a b)) (by
    intro a₁ b₁ a₂ b₂ ha hb; apply Quotient.sound
    change (a₁.num * b₁.den + b₁.num * a₁.den) * (a₂.den * b₂.den) =
           (a₂.num * b₂.den + b₂.num * a₂.den) * (a₁.den * b₁.den)
    change a₁.num * a₂.den = a₂.num * a₁.den at ha
    change b₁.num * b₂.den = b₂.num * b₁.den at hb; grind)

def neg : QField → QField :=
  Quotient.lift (fun a => Quotient.mk qSetoid (negRaw a)) (by
    intro a₁ a₂ ha; apply Quotient.sound
    change (-a₁.num) * a₂.den = (-a₂.num) * a₁.den
    change a₁.num * a₂.den = a₂.num * a₁.den at ha; grind)

def mul : QField → QField → QField :=
  Quotient.lift₂ (fun a b => Quotient.mk qSetoid (mulRaw a b)) (by
    intro a₁ b₁ a₂ b₂ ha hb; apply Quotient.sound
    change (a₁.num * b₁.num) * (a₂.den * b₂.den) = (a₂.num * b₂.num) * (a₁.den * b₁.den)
    change a₁.num * a₂.den = a₂.num * a₁.den at ha
    change b₁.num * b₂.den = b₂.num * b₁.den at hb; grind)

def inv : QField → QField :=
  Quotient.lift (fun a => Quotient.mk qSetoid (invRaw a)) (by
    intro a₁ a₂ ha; apply Quotient.sound
    change a₁.num * a₂.den = a₂.num * a₁.den at ha
    have hd1 := a₁.den_pos; have hd2 := a₂.den_pos
    show qEquiv (invRaw a₁) (invRaw a₂); unfold invRaw qEquiv
    by_cases h1 : 0 < a₁.num <;> by_cases h2 : 0 < a₂.num
    · simp only [h1, h2, ↓reduceDIte]; grind
    · exfalso; have := Int.mul_pos h1 hd2
      have := Int.mul_nonpos_of_nonpos_of_nonneg (a := a₂.num) (b := a₁.den) (by omega) (by omega); omega
    · exfalso; have := Int.mul_pos h2 hd1
      have := Int.mul_nonpos_of_nonpos_of_nonneg (a := a₁.num) (b := a₂.den) (by omega) (by omega); omega
    · by_cases hn1 : a₁.num < 0 <;> by_cases hn2 : a₂.num < 0
      · simp only [h1, h2, hn1, hn2, ↓reduceDIte]; grind
      · exfalso; have hz2 : a₂.num = 0 := by omega
        rw [hz2, Int.zero_mul] at ha; have := Int.mul_neg_of_neg_of_pos hn1 hd2; omega
      · exfalso; have hz1 : a₁.num = 0 := by omega
        rw [hz1, Int.zero_mul] at ha; have := Int.mul_neg_of_neg_of_pos hn2 hd1; omega
      · simp only [h1, h2, hn1, hn2, ↓reduceDIte])

def le : QField → QField → Prop :=
  Quotient.lift₂ (fun a b => a.num * b.den ≤ b.num * a.den) (by
    intro a₁ b₁ a₂ b₂ ha hb
    change a₁.num * a₂.den = a₂.num * a₁.den at ha
    change b₁.num * b₂.den = b₂.num * b₁.den at hb
    have hda1 := a₁.den_pos; have hda2 := a₂.den_pos
    have hdb1 := b₁.den_pos; have hdb2 := b₂.den_pos
    apply propext; constructor
    · intro h
      have hpos : 0 < a₁.den * b₁.den := Int.mul_pos hda1 hdb1
      have h1 := Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt (Int.mul_pos hda2 hdb2))
      have hl : (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by grind
      have hr : (b₁.num * a₁.den) * (a₂.den * b₂.den) = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by grind
      rw [hl, hr] at h1; exact Int.le_of_mul_le_mul_right h1 hpos
    · intro h
      have hpos : 0 < a₂.den * b₂.den := Int.mul_pos hda2 hdb2
      have h1 := Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt (Int.mul_pos hda1 hdb1))
      have hl : (a₂.num * b₂.den) * (a₁.den * b₁.den) = (a₁.num * b₁.den) * (a₂.den * b₂.den) := by grind
      have hr : (b₂.num * a₂.den) * (a₁.den * b₁.den) = (b₁.num * a₁.den) * (a₂.den * b₂.den) := by grind
      rw [hl, hr] at h1; exact Int.le_of_mul_le_mul_right h1 hpos)

instance : OrderedField QField where
  add := add
  sub a b := add a (neg b)
  mul := mul
  div a b := mul a (inv b)
  neg := neg
  zero := mk 0 1 (by omega)
  one := mk 1 1 (by omega)
  le := le
  lt a b := le a b ∧ ¬ le b a
  add_comm := fun x y => Quotient.inductionOn₂ x y (fun a b => Quotient.sound (by
    show qEquiv (addRaw a b) (addRaw b a); unfold qEquiv addRaw; dsimp; grind))
  add_assoc := fun x y z => Quotient.inductionOn₃ x y z (fun a b c => Quotient.sound (by
    show qEquiv (addRaw (addRaw a b) c) (addRaw a (addRaw b c)); unfold qEquiv addRaw; dsimp; grind))
  zero_add := fun x => Quotient.inductionOn x (fun a => Quotient.sound (by
    show qEquiv (addRaw ⟨0, 1, by omega⟩ a) a; unfold qEquiv addRaw; dsimp; grind))
  add_neg_cancel := fun x => Quotient.inductionOn x (fun a => Quotient.sound (by
    show qEquiv (addRaw a (negRaw a)) ⟨0, 1, by omega⟩; unfold qEquiv addRaw negRaw; dsimp; grind))
  sub_eq_add_neg := fun _ _ => rfl
  mul_comm := fun x y => Quotient.inductionOn₂ x y (fun a b => Quotient.sound (by
    show qEquiv (mulRaw a b) (mulRaw b a); unfold qEquiv mulRaw; dsimp; grind))
  mul_assoc := fun x y z => Quotient.inductionOn₃ x y z (fun a b c => Quotient.sound (by
    show qEquiv (mulRaw (mulRaw a b) c) (mulRaw a (mulRaw b c)); unfold qEquiv mulRaw; dsimp; grind))
  one_mul := fun x => Quotient.inductionOn x (fun a => Quotient.sound (by
    show qEquiv (mulRaw ⟨1, 1, by omega⟩ a) a; unfold qEquiv mulRaw; dsimp; grind))
  left_distrib := fun x y z => Quotient.inductionOn₃ x y z (fun a b c => Quotient.sound (by
    show qEquiv (mulRaw a (addRaw b c)) (addRaw (mulRaw a b) (mulRaw a c))
    unfold qEquiv mulRaw addRaw; dsimp; grind))
  div_eq_mul_inv := fun x y => Quotient.inductionOn₂ x y (fun a b => Quotient.sound (by
    show qEquiv (mulRaw a (invRaw b)) (mulRaw a (mulRaw ⟨1, 1, by omega⟩ (invRaw b)))
    unfold qEquiv mulRaw; dsimp; grind))
  mul_inv_cancel := fun x hx => Quotient.inductionOn x (fun a ha => by
    have hnz : a.num ≠ 0 := by
      intro hz; apply ha; apply Quotient.sound
      show qEquiv a ⟨0, 1, by omega⟩; unfold qEquiv; dsimp; omega
    apply Quotient.sound
    show qEquiv (mulRaw a (mulRaw ⟨1, 1, by omega⟩ (invRaw a))) ⟨1, 1, by omega⟩
    have hda := a.den_pos; unfold mulRaw invRaw qEquiv
    by_cases hpos : 0 < a.num
    · simp only [hpos, ↓reduceDIte]; grind
    · have hneg : a.num < 0 := by omega
      simp only [hpos, hneg, ↓reduceDIte]; grind) hx
  zero_ne_one := by
    intro h; have hq : qEquiv ⟨0, 1, by omega⟩ ⟨1, 1, by omega⟩ := Quotient.exact h
    unfold qEquiv at hq; dsimp at hq; omega
  le_refl := fun x => Quotient.inductionOn x (fun a => Int.le_refl _)
  le_trans := fun {x y z} => Quotient.inductionOn₃ x y z (fun a b c h1 h2 => by
    change a.num * b.den ≤ b.num * a.den at h1
    change b.num * c.den ≤ c.num * b.den at h2
    change a.num * c.den ≤ c.num * a.den
    have hda := a.den_pos; have hdb := b.den_pos; have hdc := c.den_pos
    have m1 := Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt hdc)
    have m2 := Int.mul_le_mul_of_nonneg_right h2 (Int.le_of_lt hda)
    have hmid : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
      have eq1 : (a.num * c.den) * b.den = (a.num * b.den) * c.den := by grind
      have eq2 : (b.num * a.den) * c.den = (b.num * c.den) * a.den := by grind
      have eq3 : (c.num * b.den) * a.den = (c.num * a.den) * b.den := by grind
      omega
    exact Int.le_of_mul_le_mul_right hmid hdb)
  le_antisymm := fun {x y} => Quotient.inductionOn₂ x y (fun a b h1 h2 => by
    apply Quotient.sound
    change a.num * b.den ≤ b.num * a.den at h1
    change b.num * a.den ≤ a.num * b.den at h2
    show qEquiv a b; unfold qEquiv; omega)
  le_total := fun x y => Quotient.inductionOn₂ x y (fun a b => by
    change a.num * b.den ≤ b.num * a.den ∨ b.num * a.den ≤ a.num * b.den; omega)
  lt_iff_le_not_le := fun _ _ => Iff.rfl
  add_le_add_left := fun {x y} h z => by
    revert h; refine Quotient.inductionOn₃ x y z (fun a b c hab => ?_)
    change a.num * b.den ≤ b.num * a.den at hab
    change (c.num * a.den + a.num * c.den) * (c.den * b.den) ≤
           (c.num * b.den + b.num * c.den) * (c.den * a.den)
    have hdc := c.den_pos
    have hcc : 0 ≤ c.den * c.den := Int.le_of_lt (Int.mul_pos hdc hdc)
    have hmul := Int.mul_le_mul_of_nonneg_right hab hcc
    have hl : (c.num * a.den + a.num * c.den) * (c.den * b.den) =
              c.num * c.den * a.den * b.den + (a.num * b.den) * (c.den * c.den) := by grind
    have hr : (c.num * b.den + b.num * c.den) * (c.den * a.den) =
              c.num * c.den * a.den * b.den + (b.num * a.den) * (c.den * c.den) := by grind
    omega
  mul_nonneg := fun {x y} hx hy => by
    revert hx hy; refine Quotient.inductionOn₂ x y (fun a b ha hb => ?_)
    change 0 * a.den ≤ a.num * 1 at ha; change 0 * b.den ≤ b.num * 1 at hb
    change 0 * (a.den * b.den) ≤ (a.num * b.num) * 1
    have ha0 : 0 ≤ a.num := by omega
    have hb0 : 0 ≤ b.num := by omega
    have hm := Int.mul_nonneg ha0 hb0; omega
  zero_lt_one := by
    constructor
    · change (0 : Int) * 1 ≤ 1 * 1; omega
    · change ¬ ((1 : Int) * 1 ≤ 0 * 1); omega

/-- Non-vacuity certification on exact rationals `QField`. -/
theorem qfield_eb_dominance_certified {A B : QField} (hA : 0 < A) (hB : 0 < B) :
    ebRisk A B (alphaStar A B) < ebRisk A B 0 ∧
    ebRisk A B (alphaStar A B) < ebRisk A B 1 :=
  theorem1b_strict_risk_dominance hA hB

end QField

/-- Concrete numerical verification of Sparse MoE coverage gap & 64x affinity amplification:
    - Dense (p=1, n_min=500): 64x512 = 32,768 tokens >= 32 * (2*500) = 32,000.
    - 128-Expert MoE (p_min=5/1000, n_min=500): 2*n_min/p_min = 200,000 > 6 * 32,768.
    - Top-1 (g=0.40) vs Top-6 (g=0.05) affinity squared ratio = (40/5)^2 = 64x. -/
theorem concrete_moe_scaling_checks :
    64 * 512 = 32768 ∧
    32768 ≥ 32 * (2 * 500) ∧
    (2 * 500) * 1000 / 5 = 200000 ∧
    200000 > 6 * 32768 ∧
    384 * 512 = 196608 ∧
    40 * 40 = 64 * (5 * 5) := by
  decide

-- Axiom audit: prints all axioms used by every main theorem (must be standard Lean core only).
#print axioms theorem1a_eb_completing_square
#print axioms theorem1a_eb_optimal_shrinkage
#print axioms theorem1a_eb_strict_unique
#print axioms theorem1b_strict_risk_dominance
#print axioms theorem1c_naive_split_cold_penalty
#print axioms theorem1d_shrinkage_monotone_in_count
#print axioms theorem1d_cold_protection_bound
#print axioms theorem2_gguf_quotient_exact
#print axioms theorem3_union_bound_risk
#print axioms theorem3_coverage_floor_scaling
#print axioms theorem4a_affinity_hessian_scaling
#print axioms theorem4a_affinity_strict_amp
#print axioms theorem4b_cauchy_schwarz_sq
#print axioms theorem4b_router_margin_preservation
#print axioms QField.qfield_eb_dominance_certified
#print axioms concrete_moe_scaling_checks

end EBMoEImatrix

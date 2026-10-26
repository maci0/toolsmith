"""Before/after tool-calling accuracy on the held-out test set: base vs tuned."""
from toolsmith import eval as te
from toolsmith.config import STUDENT_MODEL, OUTPUTS

print("=== BASE ===")
base = te.run_tool_eval(STUDENT_MODEL)
print("=== TUNED (base + LoRA) ===")
tuned = te.run_tool_eval(str(OUTPUTS / "sft"))

print("\n=== DELTA (tuned - base) ===")
for k in ("name_acc", "arg_valid", "arg_exact"):
    print(f"  {k}: {base[k]:.3f} -> {tuned[k]:.3f}  ({tuned[k]-base[k]:+.3f})")
for k in ("hallucination", "false_call", "missed_call"):
    print(f"  {k}: {base[k]:.3f} -> {tuned[k]:.3f}  ({tuned[k]-base[k]:+.3f}, lower better)")

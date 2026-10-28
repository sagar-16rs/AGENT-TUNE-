
from app.router_evaluation import evaluate_router

report = evaluate_router()

print(f"Accuracy: {report['accuracy']:.1%}")
print(f"Correct: {report['correct_count']}/{report['task_count']}")
print("\nConfusion matrix:")
print(report["confusion_matrix"])

print("\nIndividual predictions:")
for item in report["predictions"]:
    status = "CORRECT" if item["correct"] else "INCORRECT"
    print(
        f"{item['task_id']}: expected={item['expected']}, "
        f"predicted={item['predicted']} [{status}]"
    )
    print(f"  Reasons: {', '.join(item['reasons'])}")

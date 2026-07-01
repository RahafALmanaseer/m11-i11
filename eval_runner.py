import sys
import eval_ner
import eval_kg
import eval_rag
from lib import metrics_reader
import argparse

def assemble_report(ner_result, kg_result, rag_result, metrics_data) -> str:
    report = "## Headline Numbers\n"
    report += f"* NER P: {ner_result[0]:.4f}\n"
    report += f"* NER R: {ner_result[1]:.4f}\n"
    report += f"* NER F1: {ner_result[2]:.4f}\n"
    report += f"* NL->Cypher EM: {kg_result[0]:.4f}\n"
    report += f"* RAG Grounding Rate: {rag_result[0]:.4f}\n"

    report += "\n## Per-Endpoint Detail\n"
    
    report += "\n### /extract\n| Doc ID | F1 |\n| --- | --- |\n"
    for item in ner_result[3]:
        f1_val = item.get('f1')
        if not isinstance(f1_val, (int, float)):
            f1_val = 0.0
        report += f"| {item.get('doc_id', 'N/A')} | {f1_val:.2f} |\n"

    report += "\n### /kg/query\n| Question ID | Match |\n| --- | --- |\n"
    for item in kg_result[1]:
        report += f"| {item.get('question_id', 'N/A')} | {item.get('match', False)} |\n"

    report += "\n### /rag/answer\n| Question ID | Grounded |\n| --- | --- |\n"
    for item in rag_result[1]:
        report += f"| {item.get('question_id', 'N/A')} | {item.get('grounded', False)} |\n"

    report += "\n## Derived /metrics Signals\n"
    report += "| Endpoint | P95 Latency (s) | Error Rate | Request Count |\n"
    report += "| --- | --- | --- | --- |\n"
    for ep in ["/extract", "/kg/query", "/rag/answer"]:
        p95 = metrics_reader.get_p95_latency(ep, body=metrics_data)
        err = metrics_reader.get_error_rate(ep, body=metrics_data)
        cnt = metrics_reader.get_request_count(ep, body=metrics_data)
        report += f"| {ep} | {p95:.3f} | {err:.2%} | {int(cnt)} |\n"
        
    return report

def main(argv=None) -> int:
    ner_data = eval_ner.run()
    kg_data = eval_kg.run()
    rag_data = eval_rag.run()
    metrics = metrics_reader.scrape_metrics()
    
    content = assemble_report(ner_data, kg_data, rag_data, metrics)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    parsed = parser.parse_args(argv)
    
    with open(parsed.output, "w") as f:
        f.write(content)
    return 0

if __name__ == "__main__":
    sys.exit(main())
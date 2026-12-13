import os
import json
import urllib.request
import urllib.error


class NeuralProposer:
    """
    وحدة التوليد العصبي (LLM Proposer):
    تتصل بنماذج الذكاء الاصطناعي عبر GitHub Models لاقتراح هياكل خوارزمية،
    وتعود تلقائياً للوضع الهجين المحلي في حال عدم توفر مفتاح API بعد.
    """

    def __init__(self):
        self.token = os.environ.get("GITHUB_TOKEN", "").strip()
        self.endpoint = "https://models.inference.ai.azure.com/chat/completions"
        self.model = "gpt-4o-mini"

    def is_connected(self):
        return bool(self.token)

    def propose_network_seed(self, n_wires, target_gates):
        if not self.is_connected():
            return None

        prompt = (
            f"You are an algorithm discovery engine. Propose an optimal sorting network "
            f"for {n_wires} wires using exactly {target_gates} compare-and-swap pairs (0-indexed). "
            f"Return ONLY a JSON array of pairs, e.g. [[0,1],[2,3]]. No markdown or text."
        )

        payload = json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "model": self.model,
            "temperature": 0.2
        }).encode("utf-8")

        req = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}"
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"].strip()
                pairs = json.loads(content)
                valid_pairs = [
                    (int(a), int(b)) for a, b in pairs
                    if 0 <= int(a) < int(b) < n_wires
                ]
                return valid_pairs[:target_gates] if valid_pairs else None
        except (urllib.error.URLError, KeyError, ValueError, json.JSONDecodeError):
            return None
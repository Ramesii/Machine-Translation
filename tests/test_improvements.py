"""Unit and integration tests for academic paper translation improvements."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from model import TransformerMT
from terminology import (
    build_glossary,
    find_glossary_matches,
    parse_custom_glossary,
    protect_academic_spans,
    restore_academic_spans,
)
from train import read_extra_pairs
from translate import Translator
from web_translation import _sentences, translate_blocks


class TestTerminologyAndSpans(unittest.TestCase):
    def test_parse_custom_glossary(self):
        raw = """
        # comment line
        ablation study = 消融实验
        self-attention -> 自注意力
        beam search\t束搜索
        perplexity: 困惑度
        """
        parsed = parse_custom_glossary(raw)
        self.assertEqual(parsed["ablation study"], "消融实验")
        self.assertEqual(parsed["self-attention"], "自注意力")
        self.assertEqual(parsed["beam search"], "束搜索")
        self.assertEqual(parsed["perplexity"], "困惑度")

    def test_find_glossary_matches_en_zh_and_zh_en(self):
        g_en = build_glossary("en-zh", use_builtin=True, custom_glossary="Mamba = Mamba状态空间模型")
        matches = find_glossary_matches(
            "We conduct an ablation study on multi-head attention and Mamba.", "en-zh", g_en
        )
        sources = [m["source"].lower() for m in matches]
        self.assertIn("ablation study", sources)
        self.assertIn("multi-head attention", sources)
        self.assertIn("mamba", sources)

        g_zh = build_glossary("zh-en", use_builtin=True)
        zh_matches = find_glossary_matches("我们在消融实验中评估了自注意力机制。", "zh-en", g_zh)
        zh_sources = [m["source"] for m in zh_matches]
        self.assertIn("消融实验", zh_sources)
        self.assertIn("自注意力", zh_sources)

    def test_protect_and_restore_academic_spans(self):
        src = "As shown in Fig. 1, Vaswani et al. (2017) use $d_k = 64$ [1, 2] and https://arxiv.org/abs/1706.03762."
        protected = protect_academic_spans(src, "en-zh", protect_spans=True)
        self.assertNotIn("Fig. 1", protected.text)
        self.assertNotIn("$d_k = 64$", protected.text)
        self.assertNotIn("[1, 2]", protected.text)
        self.assertNotIn("https://arxiv.org/abs/1706.03762", protected.text)

        # Simulate MT output with preserved placeholders (including spaced/Chinese bracket variants).
        tokens = list(protected.placeholders.keys())
        fake_mt = f"如图 {tokens[0]} 所示，使用 {tokens[1]} 【{tokens[2][1:-1]}】 和 {tokens[3]}。"
        restored = restore_academic_spans(fake_mt, protected, "en-zh")
        self.assertIn("Fig. 1", restored)
        self.assertIn("$d_k = 64$", restored)
        self.assertIn("[1, 2]", restored)
        self.assertIn("https://arxiv.org/abs/1706.03762", restored)

    def test_restore_recovers_dropped_citation(self):
        src = "Transformers outperform RNNs [12]."
        protected = protect_academic_spans(src, "en-zh", protect_spans=True)
        # Simulate a small model dropping the sentinel completely.
        restored = restore_academic_spans("模型优于循环网络。", protected, "en-zh")
        self.assertTrue(restored.endswith("[12]。"))

    def test_custom_glossary_post_enforcement(self):
        src = "We propose FoobarNet for machine translation."
        protected = protect_academic_spans(src, "en-zh", protect_spans=True, custom_glossary={"FoobarNet": "福巴网络"})
        restored = restore_academic_spans("我们提出了 FoobarNet 用于机器翻译。", protected, "en-zh")
        self.assertIn("福巴网络", restored)


class TestAcademicSentenceSplitting(unittest.TestCase):
    def test_academic_abbreviations_not_split(self):
        line = "As shown in Fig. 1, Vaswani et al. propose Eq. (2) in Sec. 3.1. Next sentence."
        sents = [s.strip() for s in _sentences(line)]
        self.assertEqual(len(sents), 2)
        self.assertEqual(sents[0], "As shown in Fig. 1, Vaswani et al. propose Eq. (2) in Sec. 3.1.")
        self.assertEqual(sents[1], "Next sentence.")


class TestModelAndTraining(unittest.TestCase):
    def test_repetition_penalty_generate(self):
        model = TransformerMT(vocab_size=64, d_model=32, nhead=4, num_layers=1, dim_feedforward=64, max_len=16)
        model.eval()
        src = torch.tensor([[1, 5, 6, 7, 2]], dtype=torch.long)
        out_greedy = model.generate(src, max_len=10, beam_size=1, repetition_penalty=1.2)
        out_beam = model.generate(src, max_len=10, beam_size=2, repetition_penalty=1.2)
        self.assertEqual(out_greedy.size(0), 1)
        self.assertEqual(out_beam.size(0), 1)

    def test_read_extra_pairs_tsv_and_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "domain.tsv"
            tsv.write_text("Self-attention mechanism\t自注意力机制\nAblation study\t消融实验\n", encoding="utf-8")
            self.assertEqual(len(read_extra_pairs(tsv)), 2)

            jsonl = Path(tmp) / "domain.jsonl"
            jsonl.write_text('{"src": "Beam search", "tgt": "束搜索"}\n', encoding="utf-8")
            self.assertEqual(read_extra_pairs(jsonl), [("Beam search", "束搜索")])

    def test_end_to_end_with_checkpoint(self):
        ckpt = ROOT / "runs" / "mixed-zh-en" / "best.pt"
        if not ckpt.exists():
            self.skipTest("Default checkpoint not present")
        translator = Translator(ckpt, "cpu")
        matched: list[dict[str, str]] = []
        glossary = build_glossary("en-zh", use_builtin=True)
        out = translate_blocks(
            translator,
            ["We perform an ablation study on self-attention [1]."],
            "en-zh",
            protect_academic=True,
            glossary=glossary,
            matched_terms=matched,
        )
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].strip())
        self.assertIn("[1]", out[0])
        self.assertTrue(any(m["source"] == "ablation study" for m in matched))


class TestPdfHelpers(unittest.TestCase):
    def test_clean_pdf_text_and_merging(self):
        from unittest.mock import MagicMock, patch

        try:
            from document_translation import PdfBlock, _is_equation_block, _merge_academic_paragraphs, clean_pdf_text
        except ImportError:
            with patch.dict(sys.modules, {"pymupdf": MagicMock(), "lxml": MagicMock(), "lxml.etree": MagicMock()}):
                from document_translation import PdfBlock, _is_equation_block, _merge_academic_paragraphs, clean_pdf_text
        self.assertEqual(clean_pdf_text("trans-\nformer and efﬁcient ﬂow"), "transformer and efficient flow")
        self.assertTrue(_is_equation_block("Attention(Q, K, V) = softmax(QK^T / √d_k)V (1)"))
        self.assertFalse(_is_equation_block("This paper introduces a novel attention mechanism for translation."))
        merged = _merge_academic_paragraphs([
            PdfBlock("We introduce a new architecture that", role="body", font_size=10.0),
            PdfBlock("replaces recurrence with self-attention.", role="body", font_size=10.0),
        ])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].text, "We introduce a new architecture that replaces recurrence with self-attention.")


if __name__ == "__main__":
    unittest.main()

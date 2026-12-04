import tempfile
import unittest
from pathlib import Path

import pandas as pd
import sentencepiece as spm

from tokenizer import train_sentencepiece


class TokenizerTests(unittest.TestCase):
    def test_icefall_special_token_ids_and_identity_normalizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "metadata_train.tsv"
            pd.DataFrame(
                {
                    "text_normalized": [
                        "سلام دنیا",
                        "می‌روم به دانشگاه",
                        "گفتار فارسی ۱۲۳",
                        "مدل کانفورمر فارسی",
                    ]
                }
            ).to_csv(metadata, sep="\t", index=False)

            lang_dir = root / "lang"
            train_sentencepiece(
                metadata_tsv=metadata,
                lang_dir=lang_dir,
                vocab_size=64,
                model_type="bpe",
                character_coverage=1.0,
                max_sentencepiece_length=4,
            )

            sp = spm.SentencePieceProcessor(model_file=str(lang_dir / "bpe.model"))
            self.assertEqual(sp.piece_to_id("<blk>"), 0)
            self.assertEqual(sp.piece_to_id("<sos/eos>"), 1)
            self.assertEqual(sp.unk_id(), 2)
            encoded_zwnj = sp.encode("می‌روم", out_type=str)
            self.assertTrue(any("\u200c" in piece for piece in encoded_zwnj))


if __name__ == "__main__":
    unittest.main()

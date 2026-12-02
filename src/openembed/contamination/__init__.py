"""Train/eval contamination detection for the OpenEmbed Stage-1 data (plan item C'5, gate G2).

Modules
-------
* ``hashing``   -- pure signature functions: image sha256 / dHash16 / pHash / same-size
  thumbnail key, text normalization, 13-gram shingles, MinHash, LSH band keys.
* ``index``     -- the MMEB-v2 image-task eval index (build, save/load, lookups).
* ``scan``      -- streams training shards, looks every image/text up in the index, applies
  the drop rules and writes shard-aligned blocklists; also the threshold calibration.
* ``blocklist`` -- the on-disk blocklist format and the reader the data adapters use.

Standard library + numpy + Pillow only (no TensorFlow, no pandas); pyarrow is needed only to
extract the eval metadata parquets. Do not add imports to this file.
"""

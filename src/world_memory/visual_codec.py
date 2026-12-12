"""Frozen spatial and semantic video encoders."""


def build_visual_codec(config):
    from .phoenix_codec import PhoenixVideoCodec

    return PhoenixVideoCodec(config.codec)

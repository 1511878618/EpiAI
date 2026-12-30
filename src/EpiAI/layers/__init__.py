from EpiAI._compat import legacy_modules

legacy_modules(
    __name__,
    {
        "AutoCorrelation": "auto_correlation",
        "Autoformer_EncDec": "autoformer_enc_dec",
        "Conv_Blocks": "conv_blocks",
        "Crossformer_EncDec": "crossformer_enc_dec",
        "DWT_Decomposition": "dwt_decomposition",
        "Embed": "embedding",
        "ETSformer_EncDec": "etsformer_enc_dec",
        "FourierCorrelation": "fourier_correlation",
        "MambaBlock": "mamba_block",
        "MSGBlock": "msg_block",
        "MultiWaveletCorrelation": "multi_wavelet_correlation",
        "Pyraformer_EncDec": "pyraformer_enc_dec",
        "SelfAttention_Family": "self_attention_family",
        "StandardNorm": "standard_norm",
        "TimeFilter_layers": "time_filter_layers",
        "Transformer_EncDec": "transformer_enc_dec",
    },
)

# EXP-001 generated tables

## main_summary

| signal | model | psnr_mean | psnr_std | ssim_mean | ssim_std | mse_mean | mse_std | scalars | bpp | train_s_mean | n_seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| highfreq_periodic | feature_grid | 13.9039 | 0.3591 | 0.6711 | 0.0312 | 0.0408 | 0.0034 | 4093 | 1.9985 | 28.3349 | 3 |
| highfreq_periodic | fourier_mlp | 15.9284 | 2.7994 | 0.7689 | 0.2020 | 0.0296 | 0.0208 | 4001 | 1.9536 | 12.4287 | 3 |
| highfreq_periodic | relu_mlp | 10.6667 | 0.0015 | 0.0113 | 0.0005 | 0.0858 | 0.0000 | 3921 | 1.9146 | 11.1698 | 3 |
| highfreq_periodic | siren | 31.8691 | 2.9953 | 0.9952 | 0.0034 | 0.0008 | 0.0005 | 3957 | 1.9321 | 11.0516 | 3 |
| multifreq_mix | feature_grid | 32.0254 | 0.0050 | 0.8195 | 0.0010 | 0.0006 | 0.0000 | 4093 | 1.9985 | 28.0457 | 3 |
| multifreq_mix | fourier_mlp | 32.5244 | 0.1599 | 0.8362 | 0.0076 | 0.0006 | 0.0000 | 4001 | 1.9536 | 12.5678 | 3 |
| multifreq_mix | relu_mlp | 24.5364 | 1.0651 | 0.5347 | 0.0381 | 0.0036 | 0.0008 | 3957 | 1.9321 | 9.7479 | 3 |
| multifreq_mix | siren | 35.8642 | 1.7811 | 0.9273 | 0.0336 | 0.0003 | 0.0001 | 3957 | 1.9321 | 11.5506 | 3 |
| random_noise | feature_grid | 11.5366 | 0.0369 | 0.2348 | 0.0105 | 0.0702 | 0.0006 | 4093 | 1.9985 | 28.6305 | 3 |
| random_noise | fourier_mlp | 11.6634 | 0.0948 | 0.2858 | 0.0258 | 0.0682 | 0.0015 | 4001 | 1.9536 | 12.2153 | 3 |
| random_noise | relu_mlp | 10.8119 | 0.0008 | 0.0117 | 0.0000 | 0.0829 | 0.0000 | 4027 | 1.9663 | 8.9168 | 3 |
| random_noise | siren | 11.9945 | 0.0235 | 0.3819 | 0.0065 | 0.0632 | 0.0003 | 3957 | 1.9321 | 11.5121 | 3 |
| smooth_lowfreq | feature_grid | 71.4778 | 0.5265 | 0.9999 | 0.0000 | 0.0000 | 0.0000 | 4093 | 1.9985 | 27.8816 | 3 |
| smooth_lowfreq | fourier_mlp | 52.4796 | 3.0773 | 0.9952 | 0.0037 | 0.0000 | 0.0000 | 4001 | 1.9536 | 12.4915 | 3 |
| smooth_lowfreq | relu_mlp | 50.0555 | 3.3581 | 0.9981 | 0.0009 | 0.0000 | 0.0000 | 3921 | 1.9146 | 11.5359 | 3 |
| smooth_lowfreq | siren | 72.1986 | 0.6331 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 3957 | 1.9321 | 11.7100 | 3 |

## storage

| signal | model | scalars | bytes_theoretical_fp32 | bytes_theoretical_fp16 | bytes_npz_fp32 | bytes_npz_fp32_compressed | bytes_npz_fp16 | bytes_torch_state_dict | bytes_config_header | bpp_theoretical_fp32 | bpp_npz_fp32 | budget | deviation_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| smooth_lowfreq | relu_mlp | 3921 | 15684 | 7842 | 18246 | 16791 | 10404 | 19829 | 25 | 1.9146 | 2.2273 | 4096 | -4.2725 |
| smooth_lowfreq | fourier_mlp | 4001 | 16004 | 8002 | 18374 | 17008 | 10372 | 20022 | 67 | 1.9536 | 2.2429 | 4096 | -2.3193 |
| smooth_lowfreq | siren | 3957 | 15828 | 7914 | 17966 | 16507 | 10052 | 19383 | 41 | 1.9321 | 2.1931 | 4096 | -3.3936 |
| smooth_lowfreq | feature_grid | 4093 | 16372 | 8186 | 17706 | 16395 | 9520 | 19130 | 263 | 1.9985 | 2.1614 | 4096 | -0.0732 |
| highfreq_periodic | relu_mlp | 3921 | 15684 | 7842 | 18246 | 16756 | 10404 | 19829 | 25 | 1.9146 | 2.2273 | 4096 | -4.2725 |
| highfreq_periodic | fourier_mlp | 4001 | 16004 | 8002 | 18374 | 16961 | 10372 | 20022 | 68 | 1.9536 | 2.2429 | 4096 | -2.3193 |
| highfreq_periodic | siren | 3957 | 15828 | 7914 | 17966 | 16745 | 10052 | 19383 | 42 | 1.9321 | 2.1931 | 4096 | -3.3936 |
| highfreq_periodic | feature_grid | 4093 | 16372 | 8186 | 17706 | 16448 | 9520 | 19130 | 263 | 1.9985 | 2.1614 | 4096 | -0.0732 |
| multifreq_mix | relu_mlp | 3957 | 15828 | 7914 | 17882 | 16484 | 9968 | 19319 | 25 | 1.9321 | 2.1829 | 4096 | -3.3936 |
| multifreq_mix | fourier_mlp | 4001 | 16004 | 8002 | 18374 | 16966 | 10372 | 20022 | 67 | 1.9536 | 2.2429 | 4096 | -2.3193 |
| multifreq_mix | siren | 3957 | 15828 | 7914 | 17966 | 16647 | 10052 | 19383 | 42 | 1.9321 | 2.1931 | 4096 | -3.3936 |
| multifreq_mix | feature_grid | 4093 | 16372 | 8186 | 17706 | 16341 | 9520 | 19130 | 263 | 1.9985 | 2.1614 | 4096 | -0.0732 |
| random_noise | relu_mlp | 4027 | 16108 | 8054 | 17654 | 16282 | 9600 | 19001 | 25 | 1.9663 | 2.1550 | 4096 | -1.6846 |
| random_noise | fourier_mlp | 4001 | 16004 | 8002 | 18374 | 16946 | 10372 | 20022 | 68 | 1.9536 | 2.2429 | 4096 | -2.3193 |
| random_noise | siren | 3957 | 15828 | 7914 | 17966 | 16600 | 10052 | 19383 | 42 | 1.9321 | 2.1931 | 4096 | -3.3936 |
| random_noise | feature_grid | 4093 | 16372 | 8186 | 17706 | 16415 | 9520 | 19130 | 263 | 1.9985 | 2.1614 | 4096 | -0.0732 |

## hp_selection

| signal | model | hp | sweep_psnr | sweep_mse | grid_median_psnr | grid_worst_psnr | n_configs | n_diverged |
|---|---|---|---|---|---|---|---|---|
| highfreq_periodic | feature_grid | {"grid_lr_mult": 10.0, "grid_ratio": 0.9, "lr": 0.01} | 13.6935 | 0.0427 | 12.5722 | 11.7634 | 12 | 0 |
| highfreq_periodic | fourier_mlp | {"lr": 0.01, "num_freqs": 64, "sigma": 10.0} | 26.4240 | 0.0023 | 17.4741 | 12.6127 | 12 | 0 |
| highfreq_periodic | relu_mlp | {"depth": 4, "lr": 0.001} | 10.6665 | 0.0858 | 10.6659 | 10.6658 | 12 | 0 |
| highfreq_periodic | siren | {"lr": 0.0001, "omega0": 120.0} | 33.9506 | 0.0004 | 14.0320 | 10.6659 | 12 | 0 |
| multifreq_mix | feature_grid | {"grid_lr_mult": 10.0, "grid_ratio": 0.9, "lr": 0.01} | 32.2139 | 0.0006 | 31.7320 | 30.5276 | 12 | 0 |
| multifreq_mix | fourier_mlp | {"lr": 0.01, "num_freqs": 64, "sigma": 3.0} | 33.1951 | 0.0005 | 26.0584 | 19.1621 | 12 | 0 |
| multifreq_mix | relu_mlp | {"depth": 3, "lr": 0.01} | 25.6344 | 0.0027 | 24.6934 | 23.6370 | 12 | 0 |
| multifreq_mix | siren | {"lr": 0.0001, "omega0": 120.0} | 37.7442 | 0.0002 | 32.4136 | 27.5161 | 12 | 0 |
| random_noise | feature_grid | {"grid_lr_mult": 10.0, "grid_ratio": 0.9, "lr": 0.01} | 11.5264 | 0.0704 | 11.2848 | 11.1809 | 12 | 0 |
| random_noise | fourier_mlp | {"lr": 0.01, "num_freqs": 64, "sigma": 10.0} | 11.6869 | 0.0678 | 11.4510 | 11.2117 | 12 | 0 |
| random_noise | relu_mlp | {"depth": 2, "lr": 0.01} | 10.8122 | 0.0829 | 10.8096 | 10.8070 | 12 | 0 |
| random_noise | siren | {"lr": 0.001, "omega0": 120.0} | 11.9577 | 0.0637 | 11.5180 | 10.8188 | 12 | 0 |
| smooth_lowfreq | feature_grid | {"grid_lr_mult": 10.0, "grid_ratio": 0.9, "lr": 0.01} | 71.3675 | 0.0000 | 67.9987 | 63.3001 | 12 | 0 |
| smooth_lowfreq | fourier_mlp | {"lr": 0.01, "num_freqs": 64, "sigma": 3.0} | 54.0839 | 0.0000 | 29.4466 | 16.3540 | 12 | 0 |
| smooth_lowfreq | relu_mlp | {"depth": 4, "lr": 0.01} | 51.3233 | 0.0000 | 47.7274 | 44.6175 | 12 | 0 |
| smooth_lowfreq | siren | {"lr": 0.001, "omega0": 10.0} | 70.5429 | 0.0000 | 58.3467 | 35.4760 | 12 | 0 |

## rd_table

| signal | model | budget | scalars | bpp_theoretical_fp32 | bpp_npz_fp32 | psnr | ssim | mse |
|---|---|---|---|---|---|---|---|---|
| highfreq_periodic | feature_grid | 1024 | 1021 | 0.4985 | 0.6614 | 11.1253 | 0.1593 | 0.0772 |
| highfreq_periodic | feature_grid | 2048 | 2041 | 0.9966 | 1.2219 | 12.0787 | 0.3777 | 0.0620 |
| highfreq_periodic | feature_grid | 4096 | 4093 | 1.9985 | 2.1614 | 13.8734 | 0.6683 | 0.0410 |
| highfreq_periodic | feature_grid | 8192 | 8185 | 3.9966 | 4.2219 | 16.1527 | 0.8155 | 0.0243 |
| highfreq_periodic | fourier_mlp | 1024 | 993 | 0.4849 | 0.7742 | 12.1631 | 0.4488 | 0.0608 |
| highfreq_periodic | fourier_mlp | 2048 | 2001 | 0.9771 | 1.2664 | 15.5947 | 0.8092 | 0.0276 |
| highfreq_periodic | fourier_mlp | 4096 | 4001 | 1.9536 | 2.2429 | 12.7053 | 0.5358 | 0.0536 |
| highfreq_periodic | fourier_mlp | 8192 | 8033 | 3.9224 | 4.2117 | 15.2511 | 0.7849 | 0.0298 |
| highfreq_periodic | relu_mlp | 1024 | 987 | 0.4819 | 0.7947 | 10.6658 | 0.0110 | 0.0858 |
| highfreq_periodic | relu_mlp | 2048 | 1897 | 0.9263 | 1.2390 | 10.6658 | 0.0110 | 0.0858 |
| highfreq_periodic | relu_mlp | 4096 | 3921 | 1.9146 | 2.2273 | 10.6659 | 0.0110 | 0.0858 |
| highfreq_periodic | relu_mlp | 8192 | 8161 | 3.9849 | 4.2976 | 10.6664 | 0.0110 | 0.0858 |
| highfreq_periodic | siren | 1024 | 1009 | 0.4927 | 0.7537 | 37.0103 | 0.9988 | 0.0002 |
| highfreq_periodic | siren | 2048 | 1981 | 0.9673 | 1.2283 | 23.1013 | 0.9682 | 0.0049 |
| highfreq_periodic | siren | 4096 | 3957 | 1.9321 | 2.1931 | 28.5621 | 0.9913 | 0.0014 |
| highfreq_periodic | siren | 8192 | 8061 | 3.9360 | 4.1970 | 74.2268 | 1.0000 | 0.0000 |
| multifreq_mix | feature_grid | 1024 | 1021 | 0.4985 | 0.6614 | 27.8958 | 0.6571 | 0.0016 |
| multifreq_mix | feature_grid | 2048 | 2041 | 0.9966 | 1.2219 | 30.2372 | 0.7496 | 0.0009 |
| multifreq_mix | feature_grid | 4096 | 4093 | 1.9985 | 2.1614 | 32.0307 | 0.8201 | 0.0006 |
| multifreq_mix | feature_grid | 8192 | 8185 | 3.9966 | 4.2219 | 35.0963 | 0.9078 | 0.0003 |
| multifreq_mix | fourier_mlp | 1024 | 993 | 0.4849 | 0.7742 | 28.0567 | 0.6707 | 0.0016 |
| multifreq_mix | fourier_mlp | 2048 | 2001 | 0.9771 | 1.2664 | 30.7448 | 0.7730 | 0.0008 |
| multifreq_mix | fourier_mlp | 4096 | 4001 | 1.9536 | 2.2429 | 32.6252 | 0.8409 | 0.0005 |
| multifreq_mix | fourier_mlp | 8192 | 8033 | 3.9224 | 4.2117 | 35.7865 | 0.9248 | 0.0003 |
| multifreq_mix | relu_mlp | 1024 | 1009 | 0.4927 | 0.7434 | 23.0624 | 0.4849 | 0.0049 |
| multifreq_mix | relu_mlp | 2048 | 1981 | 0.9673 | 1.2180 | 23.9614 | 0.5225 | 0.0040 |
| multifreq_mix | relu_mlp | 4096 | 3957 | 1.9321 | 2.1829 | 24.3595 | 0.5310 | 0.0037 |
| multifreq_mix | relu_mlp | 8192 | 8061 | 3.9360 | 4.1868 | 25.8323 | 0.5916 | 0.0026 |
| multifreq_mix | siren | 1024 | 1009 | 0.4927 | 0.7537 | 29.2229 | 0.7529 | 0.0012 |
| multifreq_mix | siren | 2048 | 1981 | 0.9673 | 1.2283 | 35.8821 | 0.9344 | 0.0003 |
| multifreq_mix | siren | 4096 | 3957 | 1.9321 | 2.1931 | 33.9393 | 0.8904 | 0.0004 |
| multifreq_mix | siren | 8192 | 8061 | 3.9360 | 4.1970 | 41.0121 | 0.9792 | 0.0001 |
| random_noise | feature_grid | 1024 | 1021 | 0.4985 | 0.6614 | 10.9785 | 0.0623 | 0.0798 |
| random_noise | feature_grid | 2048 | 2041 | 0.9966 | 1.2219 | 11.0596 | 0.0802 | 0.0783 |
| random_noise | feature_grid | 4096 | 4093 | 1.9985 | 2.1614 | 11.5289 | 0.2324 | 0.0703 |
| random_noise | feature_grid | 8192 | 8185 | 3.9966 | 4.2219 | 12.1041 | 0.3722 | 0.0616 |
| random_noise | fourier_mlp | 1024 | 993 | 0.4849 | 0.7742 | 11.0753 | 0.1142 | 0.0781 |
| random_noise | fourier_mlp | 2048 | 2001 | 0.9771 | 1.2664 | 11.2798 | 0.1825 | 0.0745 |
| random_noise | fourier_mlp | 4096 | 4001 | 1.9536 | 2.2429 | 11.6787 | 0.2891 | 0.0679 |
| random_noise | fourier_mlp | 8192 | 8033 | 3.9224 | 4.2117 | 12.4130 | 0.4507 | 0.0574 |
| random_noise | relu_mlp | 1024 | 987 | 0.4819 | 0.6707 | 10.8063 | 0.0115 | 0.0831 |
| random_noise | relu_mlp | 2048 | 1975 | 0.9644 | 1.1531 | 10.8080 | 0.0115 | 0.0830 |
| random_noise | relu_mlp | 4096 | 4027 | 1.9663 | 2.1550 | 10.8114 | 0.0117 | 0.0830 |
| random_noise | relu_mlp | 8192 | 8185 | 3.9966 | 4.1853 | 10.8122 | 0.0117 | 0.0829 |
| random_noise | siren | 1024 | 1009 | 0.4927 | 0.7537 | 11.0483 | 0.1049 | 0.0786 |
| random_noise | siren | 2048 | 1981 | 0.9673 | 1.2283 | 11.3528 | 0.2104 | 0.0732 |
| random_noise | siren | 4096 | 3957 | 1.9321 | 2.1931 | 12.0104 | 0.3867 | 0.0629 |
| random_noise | siren | 8192 | 8061 | 3.9360 | 4.1970 | 13.3834 | 0.6103 | 0.0459 |
| smooth_lowfreq | feature_grid | 1024 | 1021 | 0.4985 | 0.6614 | 61.5136 | 0.9996 | 0.0000 |
| smooth_lowfreq | feature_grid | 2048 | 2041 | 0.9966 | 1.2219 | 63.8060 | 0.9998 | 0.0000 |
| smooth_lowfreq | feature_grid | 4096 | 4093 | 1.9985 | 2.1614 | 71.1704 | 0.9999 | 0.0000 |
| smooth_lowfreq | feature_grid | 8192 | 8185 | 3.9966 | 4.2219 | 69.9741 | 0.9999 | 0.0000 |
| smooth_lowfreq | fourier_mlp | 1024 | 993 | 0.4849 | 0.7742 | 45.6958 | 0.9916 | 0.0000 |
| smooth_lowfreq | fourier_mlp | 2048 | 2001 | 0.9771 | 1.2664 | 51.3954 | 0.9957 | 0.0000 |
| smooth_lowfreq | fourier_mlp | 4096 | 4001 | 1.9536 | 2.2429 | 53.8776 | 0.9971 | 0.0000 |
| smooth_lowfreq | fourier_mlp | 8192 | 8033 | 3.9224 | 4.2117 | 56.1554 | 0.9981 | 0.0000 |
| smooth_lowfreq | relu_mlp | 1024 | 987 | 0.4819 | 0.7947 | 44.3074 | 0.9954 | 0.0000 |
| smooth_lowfreq | relu_mlp | 2048 | 1897 | 0.9263 | 1.2390 | 42.1462 | 0.9949 | 0.0001 |
| smooth_lowfreq | relu_mlp | 4096 | 3921 | 1.9146 | 2.2273 | 53.0266 | 0.9988 | 0.0000 |
| smooth_lowfreq | relu_mlp | 8192 | 8161 | 3.9849 | 4.2976 | 51.3594 | 0.9987 | 0.0000 |
| smooth_lowfreq | siren | 1024 | 1009 | 0.4927 | 0.7537 | 66.3653 | 1.0000 | 0.0000 |
| smooth_lowfreq | siren | 2048 | 1981 | 0.9673 | 1.2283 | 67.0332 | 1.0000 | 0.0000 |
| smooth_lowfreq | siren | 4096 | 3957 | 1.9321 | 2.1931 | 72.4643 | 1.0000 | 0.0000 |
| smooth_lowfreq | siren | 8192 | 8061 | 3.9360 | 4.1970 | 71.6284 | 1.0000 | 0.0000 |

## convergence

| signal | model | seed | steps | lr | final_train_loss | rel_improve_tail | converged | best_eval_psnr | best_eval_step | status | train_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smooth_lowfreq | relu_mlp | 0 | 6000 | 0.0100 | 0.0000 | 0.0261 | True | 53.0266 | 5999 | ok | 11.8910 |
| smooth_lowfreq | relu_mlp | 1 | 6000 | 0.0100 | 0.0000 | 0.0250 | True | 46.4122 | 5999 | ok | 11.2620 |
| smooth_lowfreq | relu_mlp | 2 | 6000 | 0.0100 | 0.0000 | 0.0181 | True | 50.7278 | 5999 | ok | 11.4548 |
| smooth_lowfreq | fourier_mlp | 0 | 6000 | 0.0100 | 0.0000 | 0.0119 | True | 53.8776 | 5999 | ok | 12.2446 |
| smooth_lowfreq | fourier_mlp | 1 | 6000 | 0.0100 | 0.0000 | 0.0181 | True | 54.6096 | 5999 | ok | 12.5729 |
| smooth_lowfreq | fourier_mlp | 2 | 6000 | 0.0100 | 0.0000 | 0.0112 | True | 48.9514 | 5999 | ok | 12.6570 |
| smooth_lowfreq | siren | 0 | 6000 | 0.0010 | 0.0000 | 0.0389 | True | 72.4643 | 5999 | ok | 12.5128 |
| smooth_lowfreq | siren | 1 | 6000 | 0.0010 | 0.0000 | 0.0386 | True | 71.4760 | 5999 | ok | 11.2468 |
| smooth_lowfreq | siren | 2 | 6000 | 0.0010 | 0.0000 | 0.0371 | True | 72.6555 | 5999 | ok | 11.3703 |
| smooth_lowfreq | feature_grid | 0 | 6000 | 0.0100 | 0.0000 | 0.0125 | True | 71.1704 | 5999 | ok | 28.5742 |
| smooth_lowfreq | feature_grid | 1 | 6000 | 0.0100 | 0.0000 | 0.0103 | True | 71.1774 | 5999 | ok | 27.5343 |
| smooth_lowfreq | feature_grid | 2 | 6000 | 0.0100 | 0.0000 | 0.0151 | True | 72.0857 | 5999 | ok | 27.5364 |
| highfreq_periodic | relu_mlp | 0 | 6000 | 0.0010 | 0.0858 | 0.0000 | True | 10.6659 | 5999 | ok | 11.1419 |
| highfreq_periodic | relu_mlp | 1 | 6000 | 0.0010 | 0.0858 | 0.0000 | True | 10.6658 | 5999 | ok | 11.1104 |
| highfreq_periodic | relu_mlp | 2 | 6000 | 0.0010 | 0.0857 | 0.0000 | True | 10.6684 | 5999 | ok | 11.2570 |
| highfreq_periodic | fourier_mlp | 0 | 6000 | 0.0100 | 0.0537 | 0.0014 | True | 12.7053 | 5999 | ok | 12.2531 |
| highfreq_periodic | fourier_mlp | 1 | 6000 | 0.0100 | 0.0186 | 0.0005 | True | 17.3263 | 5999 | ok | 12.6315 |
| highfreq_periodic | fourier_mlp | 2 | 6000 | 0.0100 | 0.0169 | 0.0011 | True | 17.7535 | 5999 | ok | 12.4014 |
| highfreq_periodic | siren | 0 | 6000 | 0.0001 | 0.0015 | 0.0084 | True | 28.5621 | 5999 | ok | 11.0211 |
| highfreq_periodic | siren | 1 | 6000 | 0.0001 | 0.0006 | 0.0134 | True | 32.6450 | 5999 | ok | 11.1771 |
| highfreq_periodic | siren | 2 | 6000 | 0.0001 | 0.0004 | 0.0279 | True | 34.4000 | 5999 | ok | 10.9567 |
| highfreq_periodic | feature_grid | 0 | 6000 | 0.0100 | 0.0410 | 0.0006 | True | 13.8734 | 5999 | ok | 27.5597 |
| highfreq_periodic | feature_grid | 1 | 6000 | 0.0100 | 0.0374 | 0.0003 | True | 14.2772 | 5999 | ok | 28.3986 |
| highfreq_periodic | feature_grid | 2 | 6000 | 0.0100 | 0.0441 | 0.0002 | True | 13.5610 | 5999 | ok | 29.0464 |
| multifreq_mix | relu_mlp | 0 | 6000 | 0.0100 | 0.0037 | 0.0095 | True | 24.3595 | 5999 | ok | 10.0353 |
| multifreq_mix | relu_mlp | 1 | 6000 | 0.0100 | 0.0027 | 0.0099 | True | 25.6789 | 5999 | ok | 9.5584 |
| multifreq_mix | relu_mlp | 2 | 6000 | 0.0100 | 0.0044 | 0.0077 | True | 23.5708 | 5999 | ok | 9.6499 |
| multifreq_mix | fourier_mlp | 0 | 6000 | 0.0100 | 0.0005 | 0.0014 | True | 32.6252 | 5999 | ok | 12.3482 |
| multifreq_mix | fourier_mlp | 1 | 6000 | 0.0100 | 0.0005 | 0.0027 | True | 32.6080 | 5999 | ok | 12.6439 |
| multifreq_mix | fourier_mlp | 2 | 6000 | 0.0100 | 0.0006 | 0.0016 | True | 32.3400 | 5999 | ok | 12.7112 |
| multifreq_mix | siren | 0 | 6000 | 0.0001 | 0.0004 | 0.0071 | True | 33.9393 | 5999 | ok | 12.3343 |
| multifreq_mix | siren | 1 | 6000 | 0.0001 | 0.0002 | 0.0107 | True | 36.1995 | 5999 | ok | 11.2776 |
| multifreq_mix | siren | 2 | 6000 | 0.0001 | 0.0002 | 0.0116 | True | 37.4538 | 5999 | ok | 11.0399 |
| multifreq_mix | feature_grid | 0 | 6000 | 0.0100 | 0.0006 | 0.0005 | True | 32.0307 | 5999 | ok | 28.3073 |
| multifreq_mix | feature_grid | 1 | 6000 | 0.0100 | 0.0006 | 0.0002 | True | 32.0248 | 5999 | ok | 28.0940 |
| multifreq_mix | feature_grid | 2 | 6000 | 0.0100 | 0.0006 | 0.0003 | True | 32.0208 | 5999 | ok | 27.7359 |
| random_noise | relu_mlp | 0 | 6000 | 0.0100 | 0.0830 | 0.0000 | True | 10.8114 | 5999 | ok | 9.0547 |
| random_noise | relu_mlp | 1 | 6000 | 0.0100 | 0.0829 | 0.0000 | True | 10.8129 | 5999 | ok | 8.8435 |
| random_noise | relu_mlp | 2 | 6000 | 0.0100 | 0.0830 | 0.0000 | True | 10.8115 | 5999 | ok | 8.8522 |
| random_noise | fourier_mlp | 0 | 6000 | 0.0100 | 0.0680 | 0.0002 | True | 11.6787 | 5999 | ok | 12.2863 |
| random_noise | fourier_mlp | 1 | 6000 | 0.0100 | 0.0698 | 0.0004 | True | 11.5619 | 5999 | ok | 12.2040 |
| random_noise | fourier_mlp | 2 | 6000 | 0.0100 | 0.0669 | 0.0010 | True | 11.7497 | 5999 | ok | 12.1556 |
| random_noise | siren | 0 | 6000 | 0.0010 | 0.0629 | 0.0000 | True | 12.0104 | 5999 | ok | 11.5564 |
| random_noise | siren | 1 | 6000 | 0.0010 | 0.0630 | 0.0000 | True | 12.0057 | 5999 | ok | 11.5184 |
| random_noise | siren | 2 | 6000 | 0.0010 | 0.0636 | 0.0000 | True | 11.9676 | 5999 | ok | 11.4613 |
| random_noise | feature_grid | 0 | 6000 | 0.0100 | 0.0703 | 0.0005 | True | 11.5289 | 5999 | ok | 29.0027 |
| random_noise | feature_grid | 1 | 6000 | 0.0100 | 0.0696 | 0.0005 | True | 11.5767 | 5999 | ok | 28.6008 |
| random_noise | feature_grid | 2 | 6000 | 0.0100 | 0.0707 | 0.0004 | True | 11.5042 | 5999 | ok | 28.2881 |

## undertraining_check

| signal | model | psnr_base | steps_base | psnr_x3 | steps_x3 | train_seconds_x3 | delta_psnr | undertrained |
|---|---|---|---|---|---|---|---|---|
| smooth_lowfreq | relu_mlp | 53.0266 | 6000 | 57.2277 | 18000 | 32.1946 | 4.2010 | True |
| smooth_lowfreq | fourier_mlp | 53.8776 | 6000 | 57.5366 | 18000 | 34.3745 | 3.6590 | True |
| smooth_lowfreq | siren | 72.4643 | 6000 | 83.1011 | 18000 | 30.5528 | 10.6369 | True |
| smooth_lowfreq | feature_grid | 71.1704 | 6000 | 75.4002 | 18000 | 78.7571 | 4.2298 | True |
| highfreq_periodic | relu_mlp | 10.6659 | 6000 | 10.6714 | 18000 | 31.0108 | 0.0055 | False |
| highfreq_periodic | fourier_mlp | 12.7053 | 6000 | 12.7537 | 18000 | 34.0546 | 0.0484 | False |
| highfreq_periodic | siren | 28.5621 | 6000 | 31.0144 | 18000 | 31.0707 | 2.4523 | True |
| highfreq_periodic | feature_grid | 13.8734 | 6000 | 13.9289 | 18000 | 76.8259 | 0.0555 | False |
| multifreq_mix | relu_mlp | 24.3595 | 6000 | 25.7215 | 18000 | 28.0427 | 1.3620 | True |
| multifreq_mix | fourier_mlp | 32.6252 | 6000 | 33.0346 | 18000 | 34.9208 | 0.4094 | True |
| multifreq_mix | siren | 33.9393 | 6000 | 35.1493 | 18000 | 30.5267 | 1.2100 | True |
| multifreq_mix | feature_grid | 32.0307 | 6000 | 32.1729 | 18000 | 79.4416 | 0.1423 | False |
| random_noise | relu_mlp | 10.8114 | 6000 | 10.8234 | 18000 | 24.3573 | 0.0119 | False |
| random_noise | fourier_mlp | 11.6787 | 6000 | 11.7040 | 18000 | 33.7851 | 0.0253 | False |
| random_noise | siren | 12.0104 | 6000 | 12.0182 | 18000 | 31.0162 | 0.0078 | False |
| random_noise | feature_grid | 11.5289 | 6000 | 11.5737 | 18000 | 77.1943 | 0.0447 | False |

## roundtrip_check

| trial_id | signal | model | max_abs_err |
|---|---|---|---|
| smooth_lowfreq__relu_mlp__b4096__s0 | smooth_lowfreq | relu_mlp | 0.0000 |
| smooth_lowfreq__fourier_mlp__b4096__s0 | smooth_lowfreq | fourier_mlp | 0.0000 |
| smooth_lowfreq__siren__b4096__s0 | smooth_lowfreq | siren | 0.0000 |
| smooth_lowfreq__feature_grid__b4096__s0 | smooth_lowfreq | feature_grid | 0.0000 |
| highfreq_periodic__relu_mlp__b4096__s0 | highfreq_periodic | relu_mlp | 0.0000 |
| highfreq_periodic__fourier_mlp__b4096__s0 | highfreq_periodic | fourier_mlp | 0.0000 |
| highfreq_periodic__siren__b4096__s0 | highfreq_periodic | siren | 0.0000 |
| highfreq_periodic__feature_grid__b4096__s0 | highfreq_periodic | feature_grid | 0.0000 |
| multifreq_mix__relu_mlp__b4096__s0 | multifreq_mix | relu_mlp | 0.0000 |
| multifreq_mix__fourier_mlp__b4096__s0 | multifreq_mix | fourier_mlp | 0.0000 |
| multifreq_mix__siren__b4096__s0 | multifreq_mix | siren | 0.0000 |
| multifreq_mix__feature_grid__b4096__s0 | multifreq_mix | feature_grid | 0.0000 |
| random_noise__relu_mlp__b4096__s0 | random_noise | relu_mlp | 0.0000 |
| random_noise__fourier_mlp__b4096__s0 | random_noise | fourier_mlp | 0.0000 |
| random_noise__siren__b4096__s0 | random_noise | siren | 0.0000 |
| random_noise__feature_grid__b4096__s0 | random_noise | feature_grid | 0.0000 |

## sensitivity_check

| signal | model | selected_hp | selected_psnr | best_sens_hp | best_sens_psnr | delta_psnr | n_sens_configs |
|---|---|---|---|---|---|---|---|
| highfreq_periodic | feature_grid | {"grid_lr_mult": 10.0, "grid_ratio": 0.9, "lr": 0.01} | 13.6935 | {"grid_lr_mult": 10.0, "grid_ratio": 0.95, "lr": 0.03} | 14.4420 | 0.7484 | 8 |
| highfreq_periodic | siren | {"lr": 0.0001, "omega0": 120.0} | 33.9506 | {"lr": 0.0003, "omega0": 240.0} | 38.7460 | 4.7955 | 4 |
| multifreq_mix | feature_grid | {"grid_lr_mult": 10.0, "grid_ratio": 0.9, "lr": 0.01} | 32.2139 | {"grid_lr_mult": 10.0, "grid_ratio": 0.95, "lr": 0.03} | 32.3433 | 0.1294 | 8 |
| multifreq_mix | siren | {"lr": 0.0001, "omega0": 120.0} | 37.7442 | {"lr": 0.0001, "omega0": 240.0} | 30.5348 | -7.2094 | 4 |
| random_noise | feature_grid | {"grid_lr_mult": 10.0, "grid_ratio": 0.9, "lr": 0.01} | 11.5264 | {"grid_lr_mult": 30.0, "grid_ratio": 0.95, "lr": 0.03} | 11.6436 | 0.1172 | 8 |
| random_noise | siren | {"lr": 0.001, "omega0": 120.0} | 11.9577 | {"lr": 0.0003, "omega0": 240.0} | 12.0064 | 0.0487 | 4 |
| smooth_lowfreq | feature_grid | {"grid_lr_mult": 10.0, "grid_ratio": 0.9, "lr": 0.01} | 71.3675 | {"grid_lr_mult": 10.0, "grid_ratio": 0.95, "lr": 0.03} | 71.6498 | 0.2823 | 8 |
| smooth_lowfreq | siren | {"lr": 0.001, "omega0": 10.0} | 70.5429 | {"lr": 0.0001, "omega0": 240.0} | 28.6665 | -41.8764 | 4 |



  `
   import matplotlib
    matplotlib.use('Agg')
    from brainspy.utils.io import load_configs
    from bspysmg.data.postprocess import post_process

    CONFIGS = load_configs(
        'configs/sampling/sampling_configs_template_cdaq_to_cdaq.yaml')

    sampler = Sampler(CONFIGS)
    path_to_data = sampler.sample()

    INPUTS, OUTPUTS, INFO_DICT = post_process(path_to_data,
                                              clipping_value=None)
    print(
        f"max out {OUTPUTS.max()} max min {OUTPUTS.min()} shape {OUTPUTS.shape}"
    )
    plt.show()`
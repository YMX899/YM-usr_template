from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()
    settings.prj_dir = r'D:/KAI/Desktop/workspace-mapping - 副本/external/UETrack'
    settings.save_dir = r'D:/KAI/Desktop/workspace-mapping - 副本/external/UETrack'
    settings.results_path = r'D:/KAI/Desktop/workspace-mapping - 副本/external/UETrack/test/tracking_results'
    settings.segmentation_path = r'D:/KAI/Desktop/workspace-mapping - 副本/external/UETrack/test/segmentation_results'
    settings.network_path = r'D:/KAI/Desktop/workspace-mapping - 副本/external/UETrack/test/networks'
    settings.result_plot_path = r'D:/KAI/Desktop/workspace-mapping - 副本/external/UETrack/test/result_plots'
    return settings

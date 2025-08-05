"""
ComfyUI Video Crop Node

A custom node for ComfyUI that provides video cropping functionality using FFmpeg.
Allows precise pixel-level cropping with customizable output formats and quality settings.

Author: snomiao
Repository: https://github.com/snomiao/ComfyUI-Video-Crop
"""

from .video_crop_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# Export the mappings that ComfyUI expects
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
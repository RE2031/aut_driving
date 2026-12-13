import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'graph_ltpl_ros'

setup(
    name=package_name,
    version='0.1.0',
    # graph_ltpl (TUM, LGPL-3.0) is vendored as a top-level package next to graph_ltpl_ros
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'requirements.txt', 'README.md']),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*')),
        (os.path.join('share', package_name, 'scripts'), glob('scripts/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='race_stack',
    maintainer_email='noreply@example.com',
    description='ROS2 wrapper of TUM graph_ltpl for race_stack',
    license='LGPL-3.0-only',
    entry_points={
        'console_scripts': [
            'graph_ltpl_node = graph_ltpl_ros.graph_ltpl_node:main',
        ],
    },
)

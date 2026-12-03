import os
from glob import glob
from setuptools import setup

package_name = 'loc_eval'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team16',
    maintainer_email='team16@example.com',
    description='Localisation error vs ground truth (development only)',
    license='Apache License 2.0',
    entry_points={
        'console_scripts': [
            'loc_eval_node = loc_eval.loc_eval_node:main',
            'noise_injector_node = loc_eval.noise_injector_node:main',
        ],
    },
)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: elenadelahoz
"""


from setuptools import setup, find_packages


setup(
    name='B-SeCRET',
    version='0.1',
    package_dir={'':'src'},
    packages=find_packages('src'),
    description="A Python package to run a parametric component separation", 
    author='Elena de la Hoz',
    author_email='delahoz@berkeley.edu',
    url='https://github.com/edelahoz/BSeCRET',
    install_requires=[
        'numpy',              
        'matplotlib',  
        'emcee',
        'scipy',
        'corner',
        'healpy',
        'astropy',
        'tqdm',
	    'pandas',
	    'pysm3',
    ],
)

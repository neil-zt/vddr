# View-Dependent Dimensionality Reduction (VDDR) Prototype

As a part of **"Towards a View-Dependent Dimensionality Reduction Framework— An Attempt to Create a Stable, Efficient Perspective-Dependent Dimensionality Reduction Method."**

## Abstract

Dimensionality reduction (DR) methods employ different algorithms and objectives to map high-dimensional data into a lower-dimensional space, but they all share a common goal: to preserve the original high-dimensional structure and similarities among the data points while projecting the data to a lower-dimensional space. However, when used for visualization, after a DR method has been chosen and dimensionality reduction has been performed, in many cases the resulting static embeddings are expected to represent various high-dimensional structures, regardless of the user’s viewing perspectives, such as the user’s current focus, zoom level, and viewing angle. This paper examines existing approaches to incorporating these viewing perspectives into visualization, through strategies such as local-global hybrid objectives, hierarchical embeddings, and interactive refinement. Then, it incorporates methods from previous work to propose a new approach for perspective-dependent dimensionality reduction that preserves transitional smoothness and consistency, while maintaining the computational efficiency and improving user experience. 

## Files

| File | Contents |
|---|---|
| `main.ipynb` | Computations used in the paper |
| `support.py` | Plumbing only: inlcudes the three datasets and the interactive window |

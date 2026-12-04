"""
Calculation functions of DomHMM: order parameter, area per lipid, Voronoi weight matrix, Getis-Ord statistic, core
lipid assignment and hierarchical clustering.
"""
import numpy as np
from MDAnalysis.lib.distances import minimize_vectors
from scipy.spatial import ConvexHull, Voronoi  # pylint: disable=no-name-in-module


def calc_order_parameter(chain):
    """
    Calculate average Scc order parameters per acyl chain according to the equation:

    S_cc = (3 * cos( theta )^2 - 1) / 2,

    where theta describes the angle between the z-axis of the system and the vector between two subsequent tail
    beads.

    Periodic boundary conditions are handled by applying the minimum image convention to every bond vector,
    so the result does not depend on whether molecules are whole or broken across the box edges. This is valid
    as long as no bond is longer than half of the shortest box vector, which always holds for real systems.

    Parameters
    ----------
    chain : Selection
        MDAnalysis Selection object

    Returns
    -------
    s_cc : numpy.ndarray
        Mean S_cc parameter for the selected chain of each residue
    """

    pos = chain.positions
    resindices = chain.resindices

    # Bond vectors between two subsequent tail beads. Vectors spanning two different residues are discarded.
    vec = np.diff(pos, axis=0)
    same_residue = np.diff(resindices) == 0
    vec = vec[same_residue]

    # Minimum image convention (supports orthorhombic and triclinic boxes)
    box = chain.dimensions
    if box is not None and np.all(box[:3] > 0):
        vec = minimize_vectors(vec, box)

    # Normalize and take the z-component (z-axis as membrane normal); take care of the machine precision
    # TODO z axis multiplication inside. It needs to be changed in future work
    vec_norm = np.linalg.norm(vec, axis=1)
    cos_theta = np.clip(vec[:, 2] / vec_norm, -1., 1.)
    p2 = 0.5 * (3 * cos_theta ** 2 - 1)

    # Average per residue, keeping the order in which residues appear in the selection
    res_id_per_atom = np.concatenate(([0], np.cumsum(np.diff(resindices) != 0)))
    n_res = res_id_per_atom[-1] + 1 if len(res_id_per_atom) else 0
    res_id_per_vec = res_id_per_atom[1:][same_residue]
    counts = np.bincount(res_id_per_vec, minlength=n_res)
    sums = np.bincount(res_id_per_vec, weights=p2, minlength=n_res)
    s_cc = sums / counts

    return s_cc


def area_per_lipid_vor(coor_xy, boxdim, frac):
    """
    Calculation of the area per lipid employing Voronoi tessellation on coordinates mapped to the xy plane.
    The function takes also the periodic boundary conditions of the box into account.

    Parameters
    ----------
    coor_xy : numpy.ndarray
        Coordinates of upper/lower leaflet
    boxdim : numpy.ndarray
        Length of box vectors in all directions
    frac : float
        Fraction of box length in x and y outside the unit cell considered for Voronoi calculation

    Returns
    -------
    vor : Voronoi Tessellation
        Scipy's Voronoi Diagram object
    apl : Area per lipid
        Area per lipid based on Scipy's Voronoi Diagram
    pbc_idx : Indices
        Unit cell indices for periodic image coordinates
    """

    # Number of points in the plane
    ncoor = coor_xy.shape[0]
    bx = boxdim[0]
    by = boxdim[1]
    # Create periodic images of the coordinates
    # to take periodic boundary conditions into account

    # Store coordinates of periodic images
    pbc = np.zeros((9 * ncoor, 2), dtype=np.float32)
    # Store unit cell indices for coordinates of periodic images
    pbc_idx = np.arange(9 * ncoor, dtype=np.int64) % ncoor

    # Iterate over all possible periodic images
    k = 0
    for i in [0, -1, 1]:
        for j in [0, -1, 1]:
            # Multiply the coordinates in a direction
            pbc[k * ncoor: (k + 1) * ncoor, 0] = coor_xy[:, 0] % bx + i * bx
            pbc[k * ncoor: (k + 1) * ncoor, 1] = coor_xy[:, 1] % by + j * by
            k += 1

    # Create a boolean mask for positions within the unit cell and a smaller fraction of positions outside the
    # unit cell
    # Check along x-axis
    f0 = pbc[:, 0] >= -frac * bx
    f1 = pbc[:, 0] <= bx + frac * bx

    # Check along y-axis
    f2 = pbc[:, 1] >= -frac * by
    f3 = pbc[:, 1] <= by + frac * by

    # Merge the four masks together
    mask = f0 * f1 * f2 * f3

    # Filter positions and unit cell indices of all periodic images
    pbc = pbc[mask]
    pbc_idx = pbc_idx[mask]

    # Call scipy's Voronoi implementation
    # There is the (rare!) possibility that two points have the exact same xy positions,
    # to prevent issues at further calculation steps, the qhull_option "QJ" was employed to introduce small random
    # displacement of the points to resolve these issue.

    # IMPORTANT: The use of "QJ" makes the resulting Voronoi diagram depending on frac. Values for ridge lengths
    # can vary!
    vor = Voronoi(pbc, qhull_options="QJ")

    # Iterate over all members of the unit cell and calculate their occupied area
    apl = np.array([ConvexHull(vor.vertices[vor.regions[vor.point_region[i]]]).volume for i in range(ncoor)])

    return vor, apl, pbc_idx


def calc_weight_matrix(vor, pbc_idx, coor_xy):
    """
    Calculate the weight factors between neighbored lipid pairs based on a Voronoi tessellation.

    Parameters
    ----------
    vor : Voronoi Tessellation
        Scipy's Voronoi Diagram object
    pbc_idx : Indices
        Unit cell indices of periodic image coordinates
    coor_xy : numpy.ndarray
        Coordinates of upper/lower leaflet

    Returns
    -------
    weight_matrix : numpy.ndarray
        Weight factors wij between neighbored lipid pairs.
        Is 0 if lipids are not directly neighbored.
    """

    # Number of points in the plane
    ncoor = coor_xy.shape[0]

    # Calculate the distance for all pairs of points between which a ridge exists
    dij = vor.points[vor.ridge_points[:, 0]] - vor.points[vor.ridge_points[:, 1]]
    dij = np.sqrt(np.sum(dij ** 2, axis=1))

    # There is the (rare!) possibility that two points have the exact same xy positions,
    # to prevent issues at further calculation steps, their distance is set to a very small
    # distance of 4.7 Angstrom (2 times the VdW radius of a regular bead in MARTINI3)
    dij[dij < 1E-5] = 4.7

    # Calculate the distance for all pairs of vertices connected via a ridge
    vert_idx = np.array(vor.ridge_vertices)
    bij = vor.vertices[vert_idx[:, 0]] - vor.vertices[vert_idx[:, 1]]
    bij = np.sqrt(np.sum(bij ** 2, axis=1))

    # INFO: vor.ridge_points and vor.ridge_vertices should be sorted -> Check vor.ridge_dict

    # Calculate weight factor
    wij = bij / dij

    # Set up an empty array to store the weight factors for each lipid
    weight_matrix = np.zeros((ncoor, ncoor))

    # Select all indices of ridges that contain members of the unit cell
    mask_unit_cell = np.logical_or(vor.ridge_points[:, 0] < ncoor, vor.ridge_points[:, 1] < ncoor)

    # Apply the modulus operator since some of the indices in "unit_cell_point" will point to coordinates outside
    # the unit cell. Applying the modulus operator "%" will allow an indexing of the "weight_matrix". However, some
    # of the indices in "unit_cell_point" will be doubled that shouldn't be an issue since the same weight factor is
    # then just put several times in the same entry of the array (no summing or something similar!)

    # Transform the indices in vor.ridge_points back to unit cell indices -> Filter than for all indices of
    # ridges that contain members of the unit cell
    unit_cell_point = pbc_idx[vor.ridge_points][mask_unit_cell]

    weight_matrix[unit_cell_point[:, 0], unit_cell_point[:, 1]] = wij[mask_unit_cell]
    weight_matrix[unit_cell_point[:, 1], unit_cell_point[:, 0]] = wij[mask_unit_cell]
    return weight_matrix


def calc_getis_ord(weight_matrix, order_states, use_average):
    """
    Calculation of the Getis Ord statistic. The function distinguishes between the "classic" Getis-Ord statistic
    as used by Park & Im (10.1021/acs.jctc.8b00828, 2019) and the modification proposed by Trollmann & Böckmann
    (10.1016/bs.mie.2024.03.006, 2024).

    Parameters
    ----------
    weight_matrix : numpy.ndarray
        Weights from the Voronoi Tessellation
    order_states : numpy.ndarray
        Average Scc order parameters for each considered lipid
    use_average : bool
        True : Use "classic" Getis-Ord, False: Use modification

    Returns
    -------
    g_star : numpy.ndarray
        G*i value of each lipid
    """

    n = weight_matrix.shape[0]

    w_star_i = np.sum(weight_matrix, axis=-1)  # + w_ii
    s_star_1i = np.sum(weight_matrix**2, axis=-1)  # + w_ii**2

    # Empirical standard deviation over all order states in the leaflet
    s = np.std(order_states, ddof=1)

    # Employ matrix-vector multiplication
    so = weight_matrix @ order_states

    # Calculate the numerator for G*i
    if use_average:
        nom = so - w_star_i * np.mean(order_states)
    else:
        # Use the modification from Trollmann & Böckmann
        nom = so - w_star_i * 0.5

    # Calculate the denominator for G*i
    denom = s * np.sqrt((n * s_star_1i - w_star_i ** 2) / (n - 1))

    g_star = nom / denom

    return g_star


def assign_core_lipids(weight_matrix_f, g_star_i_f, order_states_f, w_ii_f, z_score):
    """
    Assign lipids as core members (aka lipids with a high positive autocorrelation)
    depending on the Getis-Ord spatial local autocorrelation statistic.

    Parameters
    ----------
    weight_matrix_f : numpy.ndarray
        Matrix containing the weight factors between all lipid pairs at one time step
    g_star_i_f : numpy.ndarray
        Getis-Ord spatial local autocorrelation statistic for every lipid at one time step
    order_states_f: numpy.ndarray
        Order states for every lipid at one time step
    w_ii_f: numpy.ndarray
        Self-influence weight factor for every lipid at one time step
    z_score: dict
        Contains boundary of the reaction region

    Returns
    -------
    core_lipids : numpy.ndarray (bool)
        Contains a TRUE value if the lipid is a core member, otherwise it FALSE
    """

    # Define boundary of the reaction region
    z1_a = z_score["z1_a"]
    z_a = z_score["z_a"]

    # Assign core members according to their auto-correlation
    core_lipids = g_star_i_f > z1_a

    # Assign lipids with a mid-range auto-correlation (-z_1-a, z_1-a) * Ordered
    low_corr = (g_star_i_f <= z1_a) & (g_star_i_f >= z_a) & (order_states_f == 1)

    # Add iteratively new lipids to the core members
    n_cores_old = np.inf
    n_cores_new = np.sum(core_lipids)

    # Iterate until self-consistency is reached
    while n_cores_old != n_cores_new:
        # Check how tightly the lipids are connected to the core members
        new_core_lipids = (weight_matrix_f[core_lipids].sum(0) > w_ii_f) & low_corr

        # Assign lipids to core members if condition is fulfilled
        core_lipids[new_core_lipids] = True

        # Update number of core lipids
        n_cores_old = n_cores_new
        n_cores_new = np.sum(core_lipids)

    return core_lipids


def hierarchical_clustering(weight_matrix_f, w_ii_f, core_lipids):
    """
    Hierarchical clustering approach to identify spatial related Lo domains.

    Parameters
    ----------
    weight_matrix_f : numpy.ndarray
        Matrix containing the weight factors between all lipid pairs at one time step
    w_ii_f: numpy.ndarray
        Self-influence weight factor for every lipid at one time step
    core_lipids : numpy.ndarray
        Array contains information which lipid is assigned as core member

    Returns
    -------
    clusters : dict
        The dictionary contains each found cluster
    """

    # Row slicing of scipy sparse arrays is very slow inside the merge loops below. The matrix is small
    # (n_lipids x n_lipids per leaflet), so a dense copy is cheap and gives identical results.
    if hasattr(weight_matrix_f, "toarray"):
        weight_matrix_f = weight_matrix_f.toarray()

    # Merge iteratively clusters
    n_clusters_old = np.inf
    n_clusters_new = np.sum(core_lipids)

    # Get the indices of the core lipids
    core_lipids_id = np.where(core_lipids)[0]

    # Store clusters in a Python dictionary
    # Initialize all core lipids as clusters
    clusters = dict(zip(core_lipids_id.astype("U"), [[idx] for idx in core_lipids_id]))

    # Iterate until self-consistency is reached
    while n_clusters_old != n_clusters_new:
        # Get a list of the IDs of current clusters
        cluster_ids = list(clusters.keys())

        # Iterate over all clusters i
        for i, id_i in enumerate(cluster_ids):
            # If cluster i was already merged and deleted, skip it!
            if id_i not in clusters.keys():
                continue

            # The cluster weights are defined as the sum
            # over the weights of all lipid members
            cluster_weights_i = np.sum(weight_matrix_f[clusters[id_i]], axis=0)

            # Compare cluster weights to the self-influence of each lipid
            merge_condition_i = cluster_weights_i > w_ii_f

            # Iterate over all clusters j
            for id_j in cluster_ids[(i + 1):]:
                # Do not merge a cluster with itself
                if id_i == id_j:
                    continue
                # If cluster j was already merged and deleted, skip it!
                if id_j not in clusters.keys():
                    continue

                # Calculate cluster weights and compare to lipids self-influence
                cluster_weights_j = np.sum(weight_matrix_f[clusters[id_j]], axis=0)
                merge_condition_j = cluster_weights_j > w_ii_f

                # If the condition is fulfilled for any lipid -> Merge the clusters
                if np.any(merge_condition_i[clusters[id_j]]) or np.any(merge_condition_j[clusters[id_i]]):
                    # Merge cluster j into cluster i
                    clusters[id_i] += clusters[id_j]

                    # Delete cluster j from the cluster dict
                    del clusters[id_j]

        # Update cluster numbers
        n_clusters_old = n_clusters_new
        n_clusters_new = len(clusters.keys())

    return clusters

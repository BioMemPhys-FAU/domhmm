"""
Plot functions of DomHMM: Gaussian mixture and hidden Markov models, HMM convergence and predictions, Getis-Ord
statistic and clustering results. The functions take a PropertyCalculation object as self and are used as its methods.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from . import algorithms


def mixture_plot(self, resname, gmm_model, hmm_model, leaflet=None, pdf=None):

    """
    Plot results of the Gaussian Mixture Model for each residue type.
    The function should help to spot flaws in the results of the Gaussian Mixture Model.

    The Gaussian Mixture Model in DomHMM is trained on a three-dimensional space (1 APL + 2 Acyl chains), hence also
    its ouput (mean vectors and covariance matrices) are three-dimensional. However, plots in 3 dimensions are
    rather hard to understand, therefore we plot here the projections of the raw/fitted probability densities on the
     xz, yz, and xy plane.

    Parameters
    ----------
    resname : str
        Resname of the actual residue type
    gmm_model : GaussianMixture Model
        Scikit-learn object
    hmm_model : Hidden Markow Model
        hmmlearn object
    leaflet : int or None
        If membrane is asymmetric ensure that plots are made for upper and lower leaflet
    pdf : matplotlib.backends.backend_pdf.PdfPages or None
        Open multi-page PDF. If given, the figure is appended to it as a new page.
        If None, the figure is saved as a separate file (GMM_<resname>[_<leaflet>].pdf) as before.
    """

    # Define parameters that define a grid for the calculations of the fitted distributions
    # The chosen values should cover a wide range of different use cases as long as enough sample data is provided!
    min_apl, max_apl, step_apl = 0, 200, .5
    min_scc, max_scc, step_scc = -.55, 1.05, .05

    x01, y01 = np.mgrid[min_apl:max_apl:step_apl, min_scc:max_scc:step_scc]
    x2, y2 = np.mgrid[min_scc:max_scc:step_scc, min_scc:max_scc:step_scc]

    xy01 = np.dstack((x01, y01))
    xy2 = np.dstack((x2, y2))

    apl_bins = np.linspace(min_apl, max_apl, int(np.round((max_apl - min_apl) / 1 + 1)))
    scc_bins = np.linspace(min_scc, max_scc, int(np.round((max_scc - min_scc) / 0.025 + 1)))

    # Define colors for the markers that mark the fitted means of the Gaussians
    cx = ["crimson", "cyan"]
    cx_hmm = ["orange", "hotpink"]

    # Get trainings data for this type lipid and check if its asymmetric
    train_data_per_type = self.results["train_data_per_type"][resname][1]

    if leaflet is not None:
        train_data_per_type = train_data_per_type[leaflet]

    # Page title, so each page in the merged PDF can be identified
    page_title = f"{resname}" if leaflet is None else f"{resname} (leaflet {leaflet})"

    cm = 1 / 2.54

    # Do the plot for non-sterolic lipid types
    if resname not in self.sterol_heads.keys():

        # Init suplots
        fig, ax = plt.subplots(1, 3, figsize=(35 * cm, 10 * cm))

        data = train_data_per_type.reshape(-1, 3)

        # Area per Lipid - Scc Chain A
        ax[0].hist2d(x=data[:, 0], y=data[:, 1], bins=[apl_bins, scc_bins], density=True, cmap="viridis")

        # Area per Lipid - Scc Chain B
        ax[1].hist2d(x=data[:, 0], y=data[:, 2], bins=[apl_bins, scc_bins], density=True, cmap="viridis")

        # Scc Chain A - Scc Chain B
        ax[2].hist2d(x=data[:, 1], y=data[:, 2], bins=[scc_bins, scc_bins], density=True, cmap="viridis")

        # Calculate and display fitted distributions
        # Iterate over both Gaussian distributions
        for i in range(2):
            # -------------------------------------------------------GMM--------------------------------------------

            # Area per Lipid (0) - Scc Chain A (1)
            z0 = stats.multivariate_normal(gmm_model.means_[i][0:2], gmm_model.covariances_[i][:2, :2]).pdf(
                xy01)
            # Area per Lipid (0) - Scc Chain B (2)
            z1 = stats.multivariate_normal(gmm_model.means_[i][::2], gmm_model.covariances_[i][::2, ::2]).pdf(
                xy01)
            # Scc Chain A (1) - Scc Chain B (2)
            z2 = stats.multivariate_normal(gmm_model.means_[i][1:], gmm_model.covariances_[i][1:, 1:]).pdf(xy2)

            # Plot contours -> Be aware that the first two plots share the same ranges
            ax[0].contour(x01, y01, z0, colors=[cx[i]], alpha=0.2, linewidths=2.25, zorder=25)
            ax[1].contour(x01, y01, z1, colors=[cx[i]], alpha=0.2, linewidths=2.25, zorder=25)
            ax[2].contour(x2, y2, z2, colors=[cx[i]], alpha=0.2, linewidths=2.25, zorder=25)

            del z0, z1, z2

            # Mark with a cross the means of the fitted Gaussians
            ax[0].scatter(gmm_model.means_[i][0], gmm_model.means_[i][1], marker="x", s=100, zorder=100,
                          color=cx[i])
            ax[1].scatter(gmm_model.means_[i][0], gmm_model.means_[i][2], marker="x", s=100, zorder=100,
                          color=cx[i], label=f"GMM Mean {i}")
            ax[2].scatter(gmm_model.means_[i][1], gmm_model.means_[i][2], marker="x", s=100, zorder=100,
                          color=cx[i])

            # -------------------------------------------------------HMM--------------------------------------------

            # Area per Lipid (0) - Scc Chain A (1)
            z0 = stats.multivariate_normal(hmm_model.means_[i][0:2], hmm_model.covars_[i][:2, :2]).pdf(xy01)
            # Area per Lipid (0) - Scc Chain B (2)
            z1 = stats.multivariate_normal(hmm_model.means_[i][::2], hmm_model.covars_[i][::2, ::2]).pdf(xy01)
            # Scc Chain A (1) - Scc Chain B (2)
            z2 = stats.multivariate_normal(hmm_model.means_[i][1:], hmm_model.covars_[i][1:, 1:]).pdf(xy2)

            # Plot contours -> Be aware that the first two plots share the same ranges
            ax[0].contour(x01, y01, z0, colors=[cx_hmm[i]], alpha=0.2, zorder=50, linewidths=1.25)
            ax[1].contour(x01, y01, z1, colors=[cx_hmm[i]], alpha=0.2, zorder=50, linewidths=1.25)
            ax[2].contour(x2, y2, z2, colors=[cx_hmm[i]], alpha=0.2, zorder=50, linewidths=1.25)

            del z0, z1, z2

            # Mark with a circle the means of the fitted Gaussians from the HMM
            ax[0].scatter(hmm_model.means_[i][0], hmm_model.means_[i][1], marker="o", facecolor="none", s=100,
                          zorder=100, edgecolor=cx_hmm[i])
            ax[1].scatter(hmm_model.means_[i][0], hmm_model.means_[i][2], marker="o", facecolor="none", s=100,
                          zorder=100, edgecolor=cx_hmm[i], label=f"HMM Mean {i}")
            ax[2].scatter(hmm_model.means_[i][1], hmm_model.means_[i][2], marker="o", facecolor="none", s=100,
                          zorder=100, edgecolor=cx_hmm[i])

        # Set ticks on the y axis
        for i in range(3):
            ax[i].set_yticks([-0.5, 0, 0.5, 1], [r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

        # Set ticks on the x axis
        ax[0].set_xticks(np.linspace(min_apl, max_apl, int(np.round((max_apl - min_apl) / 25 + 1))))
        ax[1].set_xticks(np.linspace(min_apl, max_apl, int(np.round((max_apl - min_apl) / 25 + 1))))
        ax[2].set_xticks([-0.5, 0, 0.5, 1], [r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])

        # Label y axis
        yl0 = ax[0].set_ylabel(r"$p(\bar{S}_{CC}^{\text{sn-2}})$", labelpad=-7, fontsize=18)
        yl1 = ax[1].set_ylabel(r"$p(\bar{S}_{CC}^{\text{sn-1}})$", labelpad=-7, fontsize=18)
        yl2 = ax[2].set_ylabel(r"$p(\bar{S}_{CC}^{\text{sn-1}})$", labelpad=-7, fontsize=18)

        # Label x axis
        xl0 = ax[0].set_xlabel(r"$p(a)$", labelpad=0, fontsize=18)
        xl1 = ax[1].set_xlabel(r"$p(a)$", labelpad=0, fontsize=18)
        xl2 = ax[2].set_xlabel(r"$p(\bar{S}_{CC}^{\text{sn-2}})$", labelpad=0, fontsize=18)

        # Make plot more readable
        for i in range(3):
            ax[i].tick_params(rotation=45)
            ax[i].grid(False)
            ax[i].tick_params(axis="both", labelsize=11)

        plt.subplots_adjust(hspace=0.1, wspace=0.25)

        lg = ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fancybox=False, framealpha=0.5,
                          facecolor="grey", ncols=4)

        st = fig.suptitle(page_title, fontsize=18)

        extra_artists = (xl0, xl1, xl2, yl0, yl1, yl2, lg, st)

    # Do the plot for sterolic lipid types
    else:

        # Init only one subplot
        fig, ax = plt.subplots(1, 1, figsize=(15 * cm, 15 * cm))

        data = train_data_per_type.reshape(-1, 2)

        # Area per Lipid - Order parameter
        ax.hist2d(x=data[:, 0], y=data[:, 1], bins=[apl_bins, scc_bins], density=True, cmap="viridis")

        # Calculate and display fitted distributions
        # Iterate over both Gaussian distributions
        for i in range(2):
            # -------------------------------------------------------GMM--------------------------------------------

            z0 = stats.multivariate_normal(gmm_model.means_[i], gmm_model.covariances_[i]).pdf(xy01)
            ax.contour(x01, y01, z0, colors=[cx[i]], alpha=0.2, linewidths=2.25, zorder=25)
            del z0

            # Mark with a cross the means of the fitted Gaussians
            ax.scatter(gmm_model.means_[i][0], gmm_model.means_[i][1], marker="x", s=100, zorder=100,
                       color=cx[i],
                       label=f"GMM Mean {i}")

            # -------------------------------------------------------HMM--------------------------------------------

            z0 = stats.multivariate_normal(hmm_model.means_[i], hmm_model.covars_[i]).pdf(xy01)
            ax.contour(x01, y01, z0, colors=[cx_hmm[i]], alpha=0.2, zorder=50, linewidths=1.25)
            del z0

            # Mark with a circle the means of the fitted Gaussians from the HMM
            ax.scatter(hmm_model.means_[i][0], hmm_model.means_[i][1], marker="o", facecolor="none", s=100,
                       zorder=100, edgecolor=cx_hmm[i], label=f"HMM Mean {i}")

        # Set ticks on the x and y axis
        ax.set_yticks([-0.5, 0, 0.5, 1], [r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])
        ax.set_xticks(np.linspace(min_apl, max_apl, int(np.round((max_apl - min_apl) / 25 + 1))))

        # Label the x and y axis
        yl = ax.set_ylabel(r"$p(P_2)$", labelpad=-7, fontsize=18)
        xl = ax.set_xlabel(r"$p(a)$", labelpad=0, fontsize=18)

        # Make plot more readable
        ax.tick_params(rotation=45)
        ax.grid(False)
        ax.tick_params(axis="both", labelsize=11)

        lg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fancybox=False, framealpha=0.5,
                       facecolor="grey", ncols=4)

        st = fig.suptitle(page_title, fontsize=18)

        extra_artists = (xl, yl, lg, st)

    # ---------------------------------------------------------Save-------------------------------------------------

    save_kwargs = {"dpi": 300, "transparent": True, "bbox_extra_artists": extra_artists, "bbox_inches": "tight"}
    if pdf is not None:
        pdf.savefig(fig, **save_kwargs)
    else:
        # Fallback: one file per lipid type (previous behaviour)
        fname = f"GMM_{resname}.pdf" if leaflet is None else f"GMM_{resname}_{leaflet}.pdf"
        fig.savefig(fname, **save_kwargs)
    plt.close(fig)


def plot_hmm_result(self):
    """
    Plots convergence of HMM model training process.
    """
    x_len = 0
    for resname, ghmm in self.results['HMM'].items():
        if self.asymmetric_membrane:
            for leaflet in range(2):
                if ghmm[leaflet] is not None:
                    x_len = max(x_len, len(ghmm[leaflet].monitor_.history) - 1)
                    plt.semilogy(np.arange(len(ghmm[leaflet].monitor_.history) - 1),
                                 np.diff(np.array(ghmm[leaflet].monitor_.history)),
                                 ls="-", label=f"{resname}_{leaflet}", lw=2)
        else:
            x_len = max(x_len, len(ghmm.monitor_.history) - 1)
            plt.semilogy(np.arange(len(ghmm.monitor_.history) - 1), np.diff(np.array(ghmm.monitor_.history)),
                         ls="-", label=resname, lw=2)
    x_len = (x_len // 100 + 1) * 100
    plt.legend(fontsize=15)
    plt.semilogy(np.arange(x_len), np.repeat(1E-4, x_len), color="k", ls="--", lw=2)
    plt.xlim(0, x_len)
    plt.ylim(1E-5, 15E5)
    plt.ylabel(r"$\Delta(log(\hat{L}))$", fontsize=18)
    plt.xlabel("Iterations", fontsize=18)
    plt.tick_params(axis="both", labelsize=11)
    plt.text(s="Tolerance 1e-4", x=1, y=1E-4 + 0.00005, color="k", fontsize=15)
    plt.title("a", fontsize=20, fontweight="bold", loc="left")
    plt.tight_layout()
    plt.savefig("a.pdf")
    plt.close()


def predict_plot(self):
    """
    Plots average ordered lipids of HMM prediction for each lipid type.
    """
    start_time = self.universe.trajectory[self.start].time
    end_time = self.universe.trajectory[self.stop - 1].time
    # Configured as printing 0.1 microsecond instead 1000 nanoseconds for readability.
    if end_time - start_time >= 1e8:
        time_unit = "ms"
        scale_factor = 1e9
    elif end_time - start_time >= 1e5:
        time_unit = "μs"
        scale_factor = 1e6
    else:
        time_unit = "ns"
        scale_factor = 1e3
    start_time /= scale_factor
    end_time /= scale_factor

    t = np.linspace(start_time, end_time, self.n_frames)
    for resname in self.unique_resnames:
        plt.plot(t, self.results['HMM_Pred'][resname].mean(0), label=resname)

    plt.xlabel(f"t ({time_unit})", fontsize=18)
    plt.ylabel(r"$\bar{O}_{Lipid}$", fontsize=18)
    plt.legend(fontsize=15, ncols=1, loc="lower left")
    plt.ylim(0, 1)
    plt.title("b", fontsize=20, fontweight="bold", loc="left")
    plt.tight_layout()
    plt.savefig("b.pdf")
    plt.close()


def getis_ord_plot(self):
    """
    Plots average order state for each lipid type per frame
    """

    # Get number of lipid residues
    resnum = len(self.unique_resnames)

    # For each residue type there is an empty list initialized
    g_star_i_temp = [[] for _ in range(resnum)]

    # Iterate over all frames
    for step in range(self.n_frames):

        # Get the indices of the lipids in leaflet 0 and 1 and their corresponding positions
        index_dict_0, _ = self.get_leaflet_step_order_index(leaflet=0, step=step)
        index_dict_1, _ = self.get_leaflet_step_order_index(leaflet=1, step=step)

        # Iterate over the lipid types
        for i, rsn in enumerate(self.unique_resnames):
            # Merge Getis-Ord values for the upper and the lower leaflet to display them as a histogram
            # The G* values should be sorted according to the indices of the resids
            if rsn in index_dict_0.keys():
                g_start_sorted_0 = self.results['Getis_Ord'][0]['g_star_i_0'][step][index_dict_0[rsn]]
            else:
                g_start_sorted_0 = []
            # The G* values should be sorted according to the indices of the resids
            if rsn in index_dict_1.keys():
                g_start_sorted_1 = self.results['Getis_Ord'][1]['g_star_i_1'][step][index_dict_1[rsn]]
            else:
                g_start_sorted_1 = []
            g_star_i_temp[i] += list(np.append(g_start_sorted_0, g_start_sorted_1))

    for i in range(resnum):
        plt.hist(g_star_i_temp[i], bins=np.linspace(-3, 3, 201), density=True, histtype="step", lw=2,
                 label=self.unique_resnames[i])

    plt.legend(fontsize=15, loc="upper left", ncols=2)

    plt.xlim(-3, 3)
    plt.ylim(0, .9)

    _ = plt.xlabel("$G^*_i$", fontsize=18)
    plt.ylabel("$p(G^*_i)$", fontsize=18)
    plt.tick_params(labelsize=11)

    plt.title("c", fontsize=20, fontweight="bold", loc="left")
    plt.tight_layout()
    plt.savefig("c.pdf")
    plt.close()


def clustering_plot(self):
    """
    Runs hierarchical clustering and plots clustering results in different frames.
    """

    n_frames = self.n_frames
    # Plot %5, %50 and %95 points of frame list
    frame_list = [int(n_frames / 20), int(n_frames / 2), int(n_frames / 1.05)]
    _, ax = plt.subplots(1, len(frame_list), figsize=(20, 5))

    # Iterate over three frames illustrate the clustering results
    for k, i in enumerate(frame_list):
        order_states_0 = self.get_leaflet_step_order(0, i)

        # Clustering
        core_lipids = algorithms.assign_core_lipids(weight_matrix_f=self.results["upper_weight_all"][i],
                                              g_star_i_f=self.results['Getis_Ord'][0]['g_star_i_0'][i],
                                              order_states_f=order_states_0,
                                              w_ii_f=self.results["Getis_Ord"][0]["w_ii_0"][i],
                                              z_score=self.results["z_score"][0])

        clusters = algorithms.hierarchical_clustering(weight_matrix_f=self.results["upper_weight_all"][i],
                                                w_ii_f=self.results["Getis_Ord"][0]["w_ii_0"][i],
                                                core_lipids=core_lipids)

        # Plot coordinates
        residue_indexes, positions = self.get_leaflet_step_order_index(leaflet=0, step=i)

        for resname, _ in residue_indexes.items():
            ax[k].scatter(positions[resname][:, 0],
                          positions[resname][:, 1], marker="s", alpha=1, s=5, label=resname)

        # Choose color scheme for clustering coloring
        colors = plt.cm.nipy_spectral(np.linspace(0, 1.0, len(clusters.values())))

        # Goto correct frame of the trajectory
        _ = self.universe.trajectory[self.start:self.stop:self.step][i]

        # Prepare positions for cluster plotting
        leaflet_assignment_mask = self.leaflet_assignment[:, i] == 0

        positions = (self.membrane.residues[leaflet_assignment_mask].atoms & self.all_heads).positions

        label_length = len(residue_indexes)

        # Iterate over clusters and plot the residues
        print(f"Number of clusters in frame {i}: {len(clusters.values())}")
        for j, val in enumerate(clusters.values()):
            idx = np.array(list(val), dtype=int)
            ax[k].scatter(positions[idx, 0],
                          positions[idx, 1],
                          s=100, marker="o", color=colors[j], zorder=-10)
        if self.tmd_protein is not None:
            label_length += 1
            proteins = np.array([np.mean(bb.positions, axis=0) for bb in self.tmd_protein["0"]])
            ax[k].scatter(
                proteins[:, 0],
                proteins[:, 1],
                s=100,
                marker="^",
                color="black",
                label="TMD Protein",
            )
        ax[k].set_xticks([])
        ax[k].set_yticks([])
        ax[k].set_aspect("equal")

    handles, labels = ax[0].get_legend_handles_labels()
    plt.figlegend(handles=handles, labels=labels, ncol=label_length, loc='lower center', fontsize=15, frameon=False)
    ax[0].set_title("d", fontsize=20, fontweight="bold", loc="left")

    ax[0].set_title(label=f"Frame {frame_list[0]}", fontsize=18)
    ax[1].set_title(label=f"Frame {frame_list[1]}", fontsize=18)
    ax[2].set_title(label=f"Frame {frame_list[2]}", fontsize=18)
    plt.subplots_adjust(left=None, bottom=None, right=None, top=None, wspace=0, hspace=None)
    plt.savefig("d.pdf")
    plt.close()

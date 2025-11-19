import os
import pandas as pd
import matplotlib.pyplot as plt

# Names of the three experiments
VERSION_BASE = "v17.1"
VERSION_BATCH = "v17.1_batch128"
VERSION_PRETRAIN = "v17.1_pretrain"

LOG_DIR = "model_logs"
PLOT_DIR = "plots"

# Window size for moving averages in the plots
ROLLING_WINDOW = 20


def load_logs(version):
    # Load the CSV log for a given version and add moving averages
    path = os.path.join(LOG_DIR, f"{version}.csv")
    df = pd.read_csv(path)

    # Moving averages for length and loss
    df["length_ma"] = df["length_mean"].rolling(ROLLING_WINDOW).mean()
    df["loss_ma"] = df["loss"].rolling(ROLLING_WINDOW).mean()

    return df


def ensure_plot_dir():
    # Make sure the output folder for plots exists
    os.makedirs(PLOT_DIR, exist_ok=True)


def plot_base(df_base):
    # Plots for the base model only (mean length and loss)

    # Mean length over training
    plt.figure(figsize=(10, 6))
    plt.plot(
        df_base["iteration"],
        df_base["length_mean"],
        label="Mean length (raw)",
        alpha=0.4,
    )
    plt.plot(
        df_base["iteration"],
        df_base["length_ma"],
        label="Mean length (moving avg)",
        linewidth=2,
    )
    plt.xlabel("Iteration")
    plt.ylabel("Mean length")
    plt.title(f"Snake – Mean Length over Training ({VERSION_BASE})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"{VERSION_BASE}_length.png"))
    plt.show()

    # Loss over training
    plt.figure(figsize=(10, 6))
    plt.plot(
        df_base["iteration"],
        df_base["loss"],
        label="Loss (raw)",
        alpha=0.4,
    )
    plt.plot(
        df_base["iteration"],
        df_base["loss_ma"],
        label="Loss (moving avg)",
        linewidth=2,
    )
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(f"Snake – Loss over Training ({VERSION_BASE})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"{VERSION_BASE}_loss.png"))
    plt.show()


def plot_batch_comparison(df_base, df_batch):
    # Compare batch size 64 (base) vs batch size 128

    # Mean length comparison
    plt.figure(figsize=(10, 6))
    plt.plot(
        df_base["iteration"],
        df_base["length_mean"],
        label="Batch 64 (raw)",
        alpha=0.4,
    )
    plt.plot(
        df_batch["iteration"],
        df_batch["length_mean"],
        label="Batch 128 (raw)",
        alpha=0.4,
    )

    plt.plot(
        df_base["iteration"],
        df_base["length_ma"],
        label="Batch 64 (MA)",
        linewidth=2,
    )
    plt.plot(
        df_batch["iteration"],
        df_batch["length_ma"],
        label="Batch 128 (MA)",
        linewidth=2,
    )

    plt.xlabel("Iteration")
    plt.ylabel("Mean length")
    plt.title(f"Snake – Mean Length vs Batch Size ({VERSION_BASE})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"{VERSION_BASE}_batch_length.png"))
    plt.show()

    # Loss comparison
    plt.figure(figsize=(10, 6))
    plt.plot(
        df_base["iteration"],
        df_base["loss"],
        label="Batch 64 (raw)",
        alpha=0.4,
    )
    plt.plot(
        df_batch["iteration"],
        df_batch["loss"],
        label="Batch 128 (raw)",
        alpha=0.4,
    )

    plt.plot(
        df_base["iteration"],
        df_base["loss_ma"],
        label="Batch 64 (MA)",
        linewidth=2,
    )
    plt.plot(
        df_batch["iteration"],
        df_batch["loss_ma"],
        label="Batch 128 (MA)",
        linewidth=2,
    )

    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(f"Snake – Loss vs Batch Size ({VERSION_BASE})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"{VERSION_BASE}_batch_loss.png"))
    plt.show()


def plot_pretrain_comparison(df_base, df_pre):
    # Compare normal DQN vs pretrained DQN

    # Mean length comparison
    plt.figure(figsize=(10, 6))
    plt.plot(
        df_base["iteration"],
        df_base["length_mean"],
        label="DQN (raw)",
        alpha=0.4,
    )
    plt.plot(
        df_pre["iteration"],
        df_pre["length_mean"],
        label="DQN pretrain (raw)",
        alpha=0.4,
    )

    plt.plot(
        df_base["iteration"],
        df_base["length_ma"],
        label="DQN (MA)",
        linewidth=2,
    )
    plt.plot(
        df_pre["iteration"],
        df_pre["length_ma"],
        label="DQN pretrain (MA)",
        linewidth=2,
    )

    plt.xlabel("Iteration")
    plt.ylabel("Mean length")
    plt.title(f"Snake – Mean Length vs Pretraining ({VERSION_BASE})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"{VERSION_BASE}_pretrain_length.png"))
    plt.show()

    # Loss comparison
    plt.figure(figsize=(10, 6))
    plt.plot(
        df_base["iteration"],
        df_base["loss"],
        label="DQN (raw)",
        alpha=0.4,
    )
    plt.plot(
        df_pre["iteration"],
        df_pre["loss"],
        label="DQN pretrain (raw)",
        alpha=0.4,
    )

    plt.plot(
        df_base["iteration"],
        df_base["loss_ma"],
        label="DQN (MA)",
        linewidth=2,
    )
    plt.plot(
        df_pre["iteration"],
        df_pre["loss_ma"],
        label="DQN pretrain (MA)",
        linewidth=2,
    )

    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(f"Snake – Loss vs Pretraining ({VERSION_BASE})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"{VERSION_BASE}_pretrain_loss.png"))
    plt.show()


def main():
    # Run all plots for the three experiments
    ensure_plot_dir()

    df_base = load_logs(VERSION_BASE)
    df_batch = load_logs(VERSION_BATCH)
    df_pre = load_logs(VERSION_PRETRAIN)

    # Base model plots
    plot_base(df_base)

    # Batch size comparison
    plot_batch_comparison(df_base, df_batch)

    # Pretraining comparison
    plot_pretrain_comparison(df_base, df_pre)


if __name__ == "__main__":
    main()

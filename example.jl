using Rimu
using QuantumNeuralStates

# Choose what GPU backend you are using
using Metal     # device = mtl
# using CUDA      # device = cu

# -------------------------------------------------------------------
# Choosing what GPU wull be running (if none -> CPU run is chosen)
# -------------------------------------------------------------------
# you can manually choose on what device (CPU/GPU) the Neural Network would run
# but this generally picks the GPU based on what package is loaded
device = select_device()

# -------------------------------------------------------------------
# Quantum System
# -------------------------------------------------------------------
N = 3 # number of particles
# M = 10 # number of sites
# addr = near_uniform(BoseFS{N,M}) # Rimu
# H = HubbardReal1D{Float32}(addr; u=0.1) # Rimu
M = 11 # number of sites
addr = BoseFS{missing, M}()                                  # phonon vacuum, variable phonon number
H    = FroehlichPolaron{Float32}(addr; D = 1, alpha = 3.0, l = 5, mode_cutoff=N)

# -------------------------------------------------------------------
# NN Model
# -------------------------------------------------------------------
replic = 2
batch  = 1024*replic
act = relu
pad = Zeros()
input = OccupationEncoding((M,), H; device=device)
l_size = 64
model = Chain(input,
              Dense(nsites(input)*nchannels(input)=>l_size, act; batch=batch, device=device), 
              Dense(l_size=>l_size, act; batch=batch, device=device), 
              Dense(l_size=>l_size, act; batch=batch, device=device), 
              Dense(l_size=>l_size, act; batch=batch, device=device), 
              Dense(l_size=>2*replic, (identity, tanh); batch=batch, device=device, init_scale=0.1);
              batch=batch, device=device)

              # Conv((3,), nchannels(input)=>32, act; batch=batch, device=device, pad=pad),
              # Conv((3,), 32=>32, act; batch=batch, device=device, pad=pad),
              # Conv((3,), 32=>32, act; batch=batch, device=device, pad=pad),
              # Conv((3,), 32=>32, act; batch=batch, device=device, pad=pad),
              # Pool(:sum; device=device),
              # Dense(32=>32, act; batch=batch, device=device),
              # Dense(32=>2*replic, (identity, tanh); batch=batch, device=device, init_scale=0.1);

ansatz = NeuralAnsatz(LogPsiSignTanh(), H, model; 
                      input_scale_func=identity, mean_field=false, replicas=replic)

# -------------------------------------------------------------------
# ALL TRAINING VARIABLES
# -------------------------------------------------------------------
phases = [
    # TrainingPhase(
    #     mode       = :energy,
    #     optimiser  = :minSR,
    #     vmc_sampler= :ctmc,
    #     stop       = StopBuffer(var_thr=1000),
    #     η          = 0.001f0,
    #     λ          = 0.001f0,
    #     d_tight    = 1f-1,
    #     skip       = [(1, 20)],  # (epoch, B) → burnin B
    #     # skip       = [(1, 20)],  # (epoch, B) → burnin B
    #     # truncation = 3*3,
    #     block_size = 10, 
    #     block_min  = 1, 
    #     patience   = 3,
    #     max_epochs = 500,
    # ),
    TrainingPhase(
        mode       = :energy,
        optimiser  = :minSR,
        vmc_sampler= :metropolis,
        stop       = StopBuffer(accept_thr=0.05),
        η          = 0.001f0,
        λ          = 0.001f0,
        # d_tight    = 1f-2,
        skip       = [(1, 20)],  # (epoch, B) → burnin B
        # skip       = [(1, 20)],  # (epoch, B) → burnin B
        # truncation = 3*3,
        block_size = 10, 
        block_min  = 6, 
        patience   = 3,
        max_epochs = 500,
    ),
    TrainingPhase(
        mode       = :energy,
        optimiser  = :minSR,
        vmc_sampler= :ctmc,
        stop       = StopBuffer(var_thr=0.001),
        η          = 0.001f0,
        λ          = 0.001f0,
        # d_tight    = 1f-2,
        skip       = [(1, 20)],  # (epoch, B) → burnin B
        # skip       = [(1, 20)],  # (epoch, B) → burnin B
        # truncation = 3*3,
        block_size = 10, 
        block_min  = 6, 
        patience   = 3,
        max_epochs = 1000,
    ),
]

# filename where learned weights (and inputs) will be stored AND if I want to load saved weights (and inputs)
# SAVEFILE = "./test_replicas/weights/test_replicas4mf_alpha10_1.txt"
# SAVE_WEIGHTS = true
# LOADFILE = "./test_replicas/weights/test_replicas4mf_alpha10_1.txt"
# LOAD_WEIGHTS = false
# MARKOVFILE = "MarkovChain.txt" # saving Markov Chain
# SAVE_MARKOV = false
# OCCFILE = "./test_replicas/fig/example_walker_distro_alpha10_1.pdf" # saving plot of final walker distribution
# OCC_PLOT = true
SAVEFILE = "./test_replicas/weights/sign_test_noMF_rep2.txt"
SAVE_WEIGHTS = true
LOADFILE = "./test_replicas/weights/sign_test_noMF.txt"
LOAD_WEIGHTS = false
MARKOVFILE = "MarkovChain.txt" # saving Markov Chain
SAVE_MARKOV = false
OCCFILE = "./test_replicas/fig/sign_test_noMF_rep2.pdf" # saving plot of final walker distribution
OCC_PLOT = true

# --------------------------------------------------------------------------------------------------------------------------------------
# TRAINING LOOP
# --------------------------------------------------------------------------------------------------------------------------------------

E, E_err, var, new_addrs = run_training_loop(H, ansatz, addr, phases; 
                                savefile=SAVEFILE, loadfile=LOADFILE, 
                                save=SAVE_WEIGHTS, load=LOAD_WEIGHTS, 
                                occfile=OCCFILE, occplot=OCC_PLOT,
                                markovfile=MARKOVFILE, markov=SAVE_MARKOV)

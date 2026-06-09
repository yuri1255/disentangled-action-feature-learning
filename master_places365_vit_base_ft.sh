#!/bin/bash
echo "";echo "";
####################################################################################################################################
ORIGINAL_SH=/data/yuri1255/projects/devias/ours/run_places365_vit_base_ft.sh
DIR=/data/yuri1255/projects/devias/ours/result/places365_vit_base_ft_100epoch
JOB_NAME=$(basename $DIR)
#######################################################DIRECTORY#####################################################################
cd ${DIR}

EACH_NODE_SH=${DIR}/SH
SLURM_OUT_DIR=${DIR}/OUT
MASTER_PORT=$((12000 + $RANDOM % 20000))

############YOUR GPUS################
declare -A NODE_LIST
declare -a orders
MASTER_NODE="vll1"
NODE_LIST["vll1"]=8;         orders+=( "vll1" )
NODE_LIST["vll2"]=;        orders+=( "vll2" )
NODE_LIST["vll3"]=;         orders+=( "vll3" )
NODE_LIST["vll4"]=;         orders+=( "vll4" )
NODE_LIST["vll5"]=;         orders+=( "vll5" )
NODE_LIST["vll6"]=;         orders+=( "vll6" )
NODE_LIST["vll7"]=;         orders+=( "vll7" )

#############Compute totals#########
NODES=0
ALL_GPUS=0
for i in "${!orders[@]}"
do
    if [[ "${NODE_LIST[${orders[$i]}]}" != "" ]]
    then
        let ALL_GPUS+=${NODE_LIST[${orders[$i]}]}
        ((NODES++))
    fi
done

echo -e "\033[2m====================\033[0m\033[1m\033[3m\033[46mJOB Information\033[0m\033[2m====================\033[0m"
echo -e "\033[33m\033[3mJOB NAME\033[0m:${JOB_NAME}"
echo -e "\033[33m\033[3mSH  DIRS\033[0m:\033[47m${ORIGINAL_SH}\033[0m"
echo -e "   \033[33m\033[3mNODES\033[0m:${NODES}"
echo -e "     \033[33m\033[3mDIR\033[0m:\033[47m${DIR}\033[0m"
echo -e "\033[33m\033[3mALL GPUS\033[0m:${ALL_GPUS}"
echo -e "\033[2m\033[1m=======================================================\033[0m"
echo ""

echo -e "\033[2m====================\033[0m\033[1m\033[3m\033[44mGPUS Information\033[0m\033[2m====================\033[0m"
color_code=0
for i in "${!orders[@]}"
do
    gpu_color=$((31 + color_code % 6))
    if [[ "${NODE_LIST[${orders[$i]}]}" == "" ]]
    then
        NODE_LIST["${orders[$i]}"]=0
    fi
    if [[ ${orders[$i]} == $MASTER_NODE ]]
    then
        echo -e -n "\033[41m${orders[$i]}\033[0m:"
    else
        echo -e -n "${orders[$i]}:"
    fi
    for (( j=1; j<=${NODE_LIST[${orders[$i]}]}; j++ ))
    do
        printf "\033[${gpu_color}m[$j]\033[0m"
    done
    printf "\n"
    ((color_code++))
done
echo -e "\033[2m\033[1m========================================================\033[0m"

####################################################################################################################################

echo -e "\033[2m\033[1m========================================================\033[0m"
echo -e "\033[3mDo you want to continue? \033[41m(y/n)\033[0m"
echo -n "Answer: "
read answer
if [[ "$answer" == "n" || "$answer" == "N" || "$answer" == "ㅜ" ]]; then
    echo "You chose to stop."
    exit 0
fi
echo "You chose to continue."

if [ -d ./OUT ] && [ -d ./SH ]; then
    echo -e "\033[47mAlready OUT,SH folder\033[0m"
else
    echo -e "\033[46mNEW OUT,SH folder\033[0m"
    mkdir -p OUT SH
fi

echo ""
echo -e "Please enter your MEMO:\033[41m('n' to skip)\033[0m"
read comment
if [ "$comment" != "n" ]; then
    start_timestamp=$(date +"%Y-%m-%d_%H-%M-%S")
    filename="info.txt"
    touch $filename
    echo "Time: $start_timestamp" >> $filename
    echo "  Job: ${JOB_NAME}" >> $filename
    echo "  GPUS: ${ALL_GPUS}" >> $filename
    echo "  Your Memo: $comment" >> $filename
    echo -e "\n\n" >> $filename
else
    echo "Skipping memo"
fi

NODE_RANK=0

for i in "${!orders[@]}"
do
    node=${orders[$i]}
    GPU_PER_NODE=${NODE_LIST[${orders[$i]}]}
    if [[ $GPU_PER_NODE -eq 0 ]]; then
        continue
    fi
    cp -i $ORIGINAL_SH $EACH_NODE_SH/$node.sh
    echo -e "Make \033[36m\033[1m$node\033[0m script\n"

    if [ ${node} == $MASTER_NODE ]; then
        sbatch -w $node \
            -J $JOB_NAME \
            --gres=gpu:$GPU_PER_NODE \
            --out $SLURM_OUT_DIR/%j_master_${JOB_NAME}.out \
            --error $SLURM_OUT_DIR/%j_master.err \
            $EACH_NODE_SH/$node.sh \
            ${MASTER_NODE} ${NODE_RANK} ${MASTER_PORT} ${SLURM_OUT_DIR} ${NODES} ${GPU_PER_NODE}
    else
        sbatch -w $node \
            -J $JOB_NAME \
            --gres=gpu:$GPU_PER_NODE \
            --out $SLURM_OUT_DIR/%j.out \
            --error $SLURM_OUT_DIR/%j.err \
            $EACH_NODE_SH/$node.sh \
            ${MASTER_NODE} ${NODE_RANK} ${MASTER_PORT} ${SLURM_OUT_DIR} ${NODES} ${GPU_PER_NODE}
    fi
    echo -e "\n"
    let NODE_RANK+=1
done

for ((num=0; num < 5; num++))
do
    squeue -u $USER
    echo -e "\n\n"
    sleep 0.5s
done

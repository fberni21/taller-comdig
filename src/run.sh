#!/bin/env bash

FILE="shakespeare.txt"
# FILE="refs.txt"
OUTPUT="out.csv"

function run_iter() {
    if [[ $4 -gt 0 ]]; then
        output=$(python src/main.py "${FILE}" "$1" "$2" "--eb-n0=$3" "--channel-encode")
        chancode="true"
    else
        output=$(python src/main.py "${FILE}" "$1" "$2" "--eb-n0=$3")
        chancode="false"
    fi
    ber=$(echo "${output}" | grep "Bit error rate after correction (Pb)" | awk -F: '{ print $2 }')
    perr=$(echo "${output}" | grep "Symbol error rate (Pe)" | awk -F: '{ print $2 }')
    echo "$1,$2,$3,${chancode},${ber},${perr}"
}

echo "scheme,order,ebn0,channelcode,ber,perr_sym" > ${OUTPUT}

for ebno in {0..10}; do
    for M in {2,4,8,16}; do
        run_iter "FSK" $M $ebno 0 >> ${OUTPUT} &
        run_iter "FSK" $M $ebno 1 >> ${OUTPUT} &
        wait
    done
    for M in {4,16}; do
        run_iter "QAM" $M $ebno 0 >> ${OUTPUT} &
        run_iter "QAM" $M $ebno 1 >> ${OUTPUT} &
        wait
    done
done

# vim: ts=4 sts=4 sw=4 et lbr
